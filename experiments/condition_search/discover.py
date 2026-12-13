"""Offline two-turn search. No tactic, move or species names enter the ranking."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

import ninjask
from pokezero.cycle_candidates import _legal, _sets
from pokezero.model import load_checkpoint
from pokezero.pilot_replay import Pilot
from pokezero.search_leaves import _run_leaf_batch_settle_and_eval
from pokezero.teams import FormatHelper, to_id

OUT = Path(__file__).parent
INPUT = Path("artifacts/phase4/direct_comparison/runs/paired003/inputs")
FORMAT = Path("artifacts/gen9championsbssregmd.json")
PLAN = Path("artifacts/phase4/league_cycle/runs/003/prepared/plan.json")


def read(path):
    return json.loads(path.read_bytes())


def player():
    torch.set_num_threads(2)
    return Pilot(
        load_checkpoint(INPUT / "player.pt", map_location="cpu", npz_path=INPUT / "target.npz")[0]
    )


def sid(mon):
    name, form = mon.split("|")[:2]
    return form or name


def condition(b):
    s = json.loads(b.projection())
    return json.dumps(
        [s["field"], *((z["sideConditions"], z["slotConditions"]) for z in s["sides"])],
        sort_keys=True,
    )


class Lab:
    def __init__(self):
        self.dex = ninjask.Dex.load(str(FORMAT))
        self.fmt = read(FORMAT)
        self.helper = FormatHelper(self.fmt, self.dex)
        plan = read(PLAN)
        self.foes = plan["history"][:3]
        self.raw = {}
        for t in plan["pool"] + plan["history"]:
            for mon in t.split("]"):
                self.raw.setdefault(sid(mon), mon)
        self.skills = {
            k: list(dict.fromkeys(map(to_id, self.helper.species_by_id[k]["abilities"].values())))
            for k in self.raw
        }

    def moves(self, k):
        keep = self.raw[k].split("|")[4].split(",")[1:]
        return [m for m in self.fmt["learnsets"][k] if m not in keep]

    def team(self, lead, ability, actor, move):
        """Same three moves, teammates and item allocation in each crossed comparison."""
        x, y = (self.raw[k].split("|") for k in (lead, actor))
        x[2], x[3] = "", ability
        y[4] = ",".join([move] + y[4].split(",")[1:])
        items = {y[2]}
        base = self.helper.base_species_key
        used = {base(lead), base(actor)}
        if len(used) != 2:
            return None
        mons = ["|".join(x), "|".join(y)]
        for m in self.foes[0].split("]") + list(self.raw.values()):
            item = m.split("|")[2]
            if base(sid(m)) not in used and (not item or item not in items):
                mons.append(m)
                items.add(item)
                used.add(base(sid(m)))
            if len(mons) == 6:
                break
        t = "]".join(mons)
        if (
            ability not in self.skills[lead]
            or move not in self.moves(actor)
            or not _legal(self.helper, t, _sets(t))
        ):
            return None
        return t

    def sources(self):
        rows = {}
        for k in self.raw:
            receiver = next(
                x
                for x in self.raw
                if self.helper.base_species_key(x) != self.helper.base_species_key(k)
            )
            for a in self.skills[k]:
                t = self.team(k, a, receiver, self.raw[receiver].split("|")[4].split(",")[0])
                if not t:
                    continue
                b = ninjask.Battle(self.dex, t, self.foes[0], 121212)
                for cmd in ("team 123", "switch 2"):
                    b.choose("p1", cmd)
                    b.choose("p2", cmd)
                rows[k, a] = condition(b)
        common = Counter(rows.values()).most_common(1)[0][0]
        groups = defaultdict(list)
        for (k, a), key in rows.items():
            if key == common:
                continue
            base = next((v for v in self.skills[k] if rows.get((k, v)) == common), None)
            if base:
                groups[key].append((k, base, a))
        print(len(rows), "openers;", len(groups), "paired conditions")
        return groups, common


def start(dex, team, enemy):
    b = ninjask.Battle(dex, team, enemy, 121212)
    b.set_logging(True)
    trackers = [ninjask.Tracker(dex, x) for x in ("p1", "p2")]
    mark = 0
    for cmd in ("team 123", "switch 2", None):
        for who, t in zip(("p1", "p2"), trackers, strict=True):
            t.feed(b.log(who, mark))
            if b.needs_choice(who):
                t.feed_battle(b)
        if not cmd:
            return b, *trackers
        mark = b.log_len()
        b.choose("p1", cmd)
        b.choose("p2", cmd)


@torch.inference_mode()
def screen(lab, pilot, teams):
    # Both sides switch, then the opponent switches again to provide the same target.
    states = list(zip(*(start(lab.dex, t, f) for t in teams for f in lab.foes), strict=True))
    seeds = range(580000, 580003)
    width = len(lab.foes)
    usable = (
        np.array(
            [
                "move 1" in b.legal_choices("p1") and "switch 3" in b.legal_choices("p2")
                for b in states[0]
            ]
        )
        .reshape(-1, 2 * width)
        .all(1)
    )
    specs = [
        (i, i, i, 0, "move 1", "switch 3", seed, 0)
        for i in range(len(states[0]))
        if usable[i // (2 * width)]
        for seed in seeds
    ]
    if not specs:
        return usable, None
    leaves = ninjask.LeafBatch.fork_and_step(*map(list, states), specs)
    s, t, ix, v = _run_leaf_batch_settle_and_eval(
        leaves, pilot.v, pilot.net, pilot.tables, torch.device("cpu")
    )
    scores = np.where(s == 1, t, np.nan)
    scores[ix] = v
    return usable, ((scores.reshape(-1, width * len(seeds)).mean(1) + 1) / 2).reshape(-1, 2).T


def nominate(q):
    """Require a new preferred action that also beats the old peak."""
    if not np.isfinite(q).all():
        raise ValueError("Incomplete screen")
    base, combo = q.argmax(1)
    if q[0, combo] == q[0, base]:
        base = combo  # A tie in the control is not a reversal.
    gain = q[1, combo] - max(q[0, base], q[1, base])
    return int(base), int(combo), float(gain)


def discover(lab, pilot, n=12, *, actors=None):
    records = []
    groups, common = lab.sources()
    for key, options in groups.items():
        lead, neutral, active = options[0]
        for actor in list(lab.raw)[:n] if actors is None else actors:
            pairs = {
                m: [lab.team(lead, a, actor, m) for a in (neutral, active)]
                for m in lab.moves(actor)
            }
            moves = [m for m, ts in pairs.items() if all(ts)]
            if not moves:
                continue
            if any(
                condition(start(lab.dex, t, f)[0]) != wanted
                for t, wanted in zip(pairs[moves[0]], (common, key))
                for f in lab.foes
            ):
                continue
            usable, q = screen(lab, pilot, [t for m in moves for t in pairs[m]])
            if q is None:
                continue
            moves = [m for m, ok in zip(moves, usable, strict=True) if ok]
            i, j, g = nominate(q)
            records.append(
                {
                    "state": json.loads(key),
                    "sources": options,
                    "actor": actor,
                    "moves": moves,
                    "values": q.tolist(),
                    "control": moves[i],
                    "move": moves[j],
                    "gain": g,
                }
            )
        print(lead, active, len(records), "matrices so far", flush=True)
    return records


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("--receivers", type=int, default=12)
    n = cli.parse_args().receivers
    if n < 1:
        cli.error("--receivers must be positive")
    result = discover(Lab(), player(), n=n)
    (OUT / "screen.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
