"""Compare lead abilities × follow-up moves on two scripted turns, then free-play elsewhere."""

from itertools import permutations
from random import Random

import numpy as np

import ninjask

from .roster import POOL


def _leaf(dex, team, foe, seed):
    # Both sides switch once. The opponent switches back into our candidate move.
    battle = ninjask.Battle(dex, team, foe, seed)
    battle.set_logging(False)
    for t, (a, b) in enumerate(
        (("team 12", "team 12"), ("switch 2", "switch 2"), ("move 1", "switch 2"))
    ):
        if a not in battle.legal_choices("p1") or b not in battle.legal_choices("p2"):
            return None
        battle.reseed(seed + t)
        try:
            battle.choose("p1", a)
            battle.choose("p2", b)
        except ValueError as exc:
            if "[Unavailable choice]" not in str(exc):
                raise
            return None
    return battle


def _table(lab, value, teams, foes, seeds):
    q = np.full((len(foes), len(teams)), np.nan)
    for i, (foe, seed) in enumerate(zip(foes, seeds, strict=True)):
        for start in range(0, len(teams), 256):
            batch, ids = [], []
            for j, team in enumerate(teams[start : start + 256], start):
                leaf = _leaf(lab.dex, team, foe, seed)
                if leaf is not None:
                    batch.append(leaf)
                    ids.append(j)
            if batch:
                q[i, ids] = value(batch)
                if not np.isfinite(q[i, ids]).all():
                    raise ValueError("Non-finite leaf value")
    return q.mean(0)


def _scores(q):
    """A move should improve the peak and its lead over the other available moves."""
    best = q.argmax(1)
    peak = q.max(1)
    rivals = np.broadcast_to(peak[:, None], q.shape).copy()
    rivals[np.arange(len(q)), best] = np.partition(q, -2)[:, -2]
    margin = q - rivals
    # Strongest achievable control move when the lead must take a different ability.
    control = np.where(np.eye(len(q), dtype=bool), -np.inf, peak[None, :]).argmax(1)
    change = margin - margin[control]
    gain = q - peak[control, None]
    return np.minimum(np.minimum(gain, margin), change), control, best, change


def probe(lab, value, seed, n_foes=3):
    """Return legal rosters with the lead first and the receiver's proposed move first."""
    if n_foes < 1:
        raise ValueError("At least one opponent required")
    rng = Random(seed)
    foes = [lab.team(rng) for _ in range(n_foes)]
    seeds = [rng.randrange(2**31) for _ in foes]
    singles = [s for s in POOL if len(lab.abilities(s)) < 2]
    tested, all_scores, rows = 0, [], []
    for lead, receiver in permutations(POOL, 2):
        if lead in singles:
            continue
        abilities, moves = lab.abilities(lead), lab.moves(receiver)
        rest = rng.sample([s for s in POOL if s not in (lead, receiver)], 2)
        # Generate the receiver first with the same set against every lead.
        raw = lab.team(Random(f"{seed}/{receiver}"), [receiver, lead, *rest]).split("]")
        raw[0], raw[1] = raw[1], raw[0]
        initial = raw[1].split("|")[4].split(",")
        variants = [
            lab.edit("]".join(raw), 1, moves=[m, *[x for x in initial if x != m][:3]])
            for m in moves
        ]
        teams = [lab.edit(t, 0, ability=a) for a in abilities for t in variants]
        tested += len(teams) * n_foes
        q = _table(lab, value, teams, foes, seeds).reshape(len(abilities), -1)
        # Only compare actions possible for every matched condition.
        ok = np.isfinite(q).all(0)
        if ok.sum() < 2:
            continue
        q = q[:, ok]
        names = np.array(moves)[ok].tolist()
        grids = np.array(teams, dtype=object).reshape(len(abilities), -1)[:, ok]
        scores, off, best, change = _scores(q)
        all_scores.append(scores.ravel())
        for i, ability in enumerate(abilities):
            j = off[i]
            for k, move in enumerate(names):
                # This named pair is recorded solely for the post-ranking diagnostic.
                watch = (
                    lead in ("pelipper", "politoed")
                    and ability == "drizzle"
                    and receiver == "archaludon"
                    and move == "electroshot"
                )
                if scores[i, k] <= 0 and not watch:
                    continue
                info = {
                    "lead": lead,
                    "ability": ability,
                    "receiver": receiver,
                    "move": move,
                    "control_ability": abilities[j],
                    "control_move": names[best[j]],
                    "score": float(scores[i, k]),
                    "value": float(q[i, k]),
                    "control_peak": float(q[j, best[j]]),
                    "margin_change": float(change[i, k]),
                }
                rows.append((info, grids[i, k], grids[j, best[j]], watch))
    flat = np.concatenate(all_scores) if all_scores else np.empty(0)
    rows.sort(key=lambda r: -r[0]["score"])
    chosen = [r for r in rows if r[0]["score"] > 0][:8]
    for info, *_ in rows:
        info["rank"] = int((flat > info["score"]).sum()) + 1
    return {
        "teams": [lab.validate(r[1]) for r in chosen],
        "controls": [lab.validate(r[2]) for r in chosen],
        "ranked": [r[0] for r in chosen],
        "diagnostic": [r[0] for r in rows if r[3]],
        "foes": foes,
        "single_ability_leads": singles,
        "n_probes": tested,
        "valid": int(flat.size),
        "positive": int((flat > 0).sum()),
    }
