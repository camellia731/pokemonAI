"""Batched singles games, with optional CPU snapshots for offline study."""

from dataclasses import dataclass

import numpy as np
import torch

import ninjask
from pokezero.model import model_obs_version, observe_batch, unpack_rich_obs


class Pilot:
    """Frozen network for batched, greedy play. Only the final policy layer may change."""

    @torch.inference_mode()
    def __init__(self, net):
        self.net = net.eval()
        self.device = next(net.parameters()).device
        self.v = model_obs_version(net)
        self.tables = net.compute_entity_tables()

    @torch.inference_mode()
    def forward(self, data):
        ids, mf, gf, am, ac = [
            torch.from_numpy(data[k].copy()).to(self.device)
            for k in ("ids", "mon_feat", "global_feat", "action_meta", "action_calc")
        ]
        lengths = np.diff(data["offsets"]).astype(np.int64)
        groups = torch.from_numpy(
            np.repeat(np.arange(len(mf), dtype=np.int64), lengths)
        ).to(self.device)
        v, _, h, tok, active = self.net.encode_state(
            ids.long(), mf, gf, self.tables, need_aux=False
        )
        logits = self.net.score_actions(
            ids.long(),
            self.tables[1],
            h,
            tok,
            active,
            am.long(),
            ac,
            groups,
            torch.from_numpy(lengths).to(self.device),
        )
        return logits.cpu().numpy().reshape(-1), v.cpu().numpy().reshape(-1)


@dataclass
class Decision:
    battle: ninjask.Battle
    trackers: tuple[ninjask.Tracker, ninjask.Tracker]
    seat: int
    choice: int
    reply: int | None
    features: np.ndarray

    def choices(self):
        return self.battle.legal_choices(f"p{1 + self.seat}")


def _logits(obs, pilot, foe):
    if foe is pilot:
        return pilot.forward(obs)[0]
    if pilot.v != foe.v:
        raise ValueError("Incompatible observation versions")
    game, seat = obs["who"].T
    us = game % 2 == seat
    sizes = np.diff(obs["offsets"]).astype(np.int64)
    by_action = np.repeat(us, sizes)
    result = np.empty(len(by_action), dtype=np.float32)
    for model, selected, actions in ((pilot, us, by_action), (foe, ~us, ~by_action)):
        if selected.any():
            view = {k: obs[k][selected] for k in ("ids", "mon_feat", "global_feat")}
            for k in ("action_meta", "action_calc"):
                view[k] = obs[k][actions]
            view["offsets"] = np.r_[0, sizes[selected].cumsum()]
            result[actions] = model.forward(view)[0]
    return result


def play(dex, cases, pilot, *, foe=None, capture=False, turn_limit=120):
    """Cases alternate seats. A 3-tuple plays preview, a 5-tuple fixes both orders.

    Capture the acting player's observable features before the engine receives
    either command. The opponent's simultaneous choice is for offline replay only.
    """
    if not cases or len(cases) % 2:
        raise ValueError("Expected at least one seat pair")
    foe = pilot if foe is None else foe
    if capture and foe is not pilot:
        raise ValueError("Use the same frozen pilot for collecting both sides")
    batch = ninjask.Batch(dex, len(cases))
    batch.turn_limit = turn_limit
    columns = list(map(list, zip(*cases, strict=True)))
    if len(columns) not in (3, 5):
        raise ValueError("Expected teams, seed and optionally both preview choices")
    slots = list(range(len(cases)))
    if capture or len(columns) == 3:
        batch.reset_many(slots, *columns[:3])
    else:
        batch.reset_many_with_preview(slots, *columns)
    traces = [[] for _ in cases]
    denied = {}
    features = []
    hook = None
    if capture:
        # Start at preview even for fixed lineups. A log replay from turn one
        # cannot recover the private request that identifies the six teammates.
        trackers = [
            (ninjask.Tracker(dex, "p1"), ninjask.Tracker(dex, "p2")) for _ in cases
        ]
        seen = [0] * len(cases)
        hook = pilot.net.policy_head2.register_forward_pre_hook(
            lambda _, args: features.append(args[0].detach().numpy())
        )
    try:
        while not all(batch.dones()):
            obs = unpack_rich_obs(observe_batch(batch, True, pilot.v), pilot.v)
            if not obs["n"]:
                raise RuntimeError("Unfinished game without a pending choice")
            rows = list(map(tuple, obs["who"].tolist()))
            if capture:
                snapshots = {}
                for game, seat in rows:
                    if game in snapshots:
                        continue
                    battle = snapshots[game] = batch.battle(game)
                    for side, tracker in enumerate(trackers[game]):
                        tracker.feed(battle.log(f"p{1 + side}", seen[game]))
                        if battle.needs_choice(f"p{1 + side}"):
                            tracker.feed_battle(battle)
                    seen[game] = battle.log_len()
                if len(columns) == 5 and obs["preview"].all():
                    flags = batch.step([columns[3 + s][i] for i, s in rows])
                    if any(flag & 1 for flag in flags):
                        raise ValueError("Refused preview")
                    continue
            logits = _logits(obs, pilot, foe)
            picks = {}
            for i, tag in enumerate(rows):
                a, b = obs["offsets"][i : i + 2]
                scores = logits[a:b]
                for j in denied.get(tag, ()):
                    if j < len(scores):
                        scores[j] = -np.inf
                if not np.isfinite(scores).any():
                    raise ValueError("No executable action")
                picks[tag] = int(scores.argmax())
            flags = batch.step(list(picks.values()))
            rejected = {g for (g, _), f in zip(rows, flags, strict=True) if f & 1}
            if capture:
                (x,) = features
                features.clear()
                if len(x) != len(logits):
                    raise ValueError("Policy features out of sync")
                for i, (game, seat) in enumerate(rows):
                    a, b = obs["offsets"][i : i + 2]
                    if (
                        seat == game % 2
                        and not obs["preview"][i]
                        and b - a > 1
                        and game not in rejected
                        and (game, seat) not in denied
                    ):
                        traces[game].append(
                            Decision(
                                snapshots[game],
                                tuple(t.copy() for t in trackers[game]),
                                seat,
                                picks[game, seat],
                                picks.get((game, 1 - seat)),
                                x[a:b].copy(),
                            )
                        )
            for tag, flag in zip(rows, flags, strict=True):
                if flag & 1:
                    denied.setdefault(tag, set()).add(picks[tag])
                else:
                    denied.pop(tag, None)
    finally:
        if hook is not None:
            hook.remove()
    scores = "".join(
        ("D" if batch.battle(i).ended else "X")
        if batch.winner(i) is None
        else ("W" if batch.winner(i) == f"p{1 + i % 2}" else "L")
        for i in range(len(cases))
    )
    return scores, traces
