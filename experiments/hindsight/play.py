"""Record simultaneous Raw decisions and test our precommitted interventions."""

import json

import numpy as np

import ninjask
from pokezero.model import observe_batch, unpack_rich_obs
from pokezero.pilot_study import label


def options(b, side):
    """Entries follow engine order. Name the actor, move and switch target even after reorders."""
    if not b.needs_choice(side):
        return []
    req = json.loads(b.request(side))
    actor = "" if req.get("teamPreview") else req["side"]["pokemon"][0]["ident"].split(": ", 1)[-1]
    forced = bool(req.get("forceSwitch"))
    return [[b.turn, actor, forced, label(req, cmd)] for cmd in b.legal_choices(side)]


def play(dex, pilot, cards, *, ordered=False, replies=None, permit=None):
    """Cards are (our team, opponent, seed, our seat, script of options).

    Match only our own current request. Each instruction gets one attempt.
    With ordered=True, a missed setup also cancels the later instruction.
    Optional replies are precommitted opponent scripts, one per card.
    Our permit function sees only the raw pick, seat and already public log.
    A match means the engine accepted the command, not that the move landed.
    A refused command may reveal information missing from an accepted-only
    replay. Exclude that trace from discovery but keep its validation score.
    """
    if not cards:
        return []
    if replies is not None and len(replies) != len(cards):
        raise ValueError("Expected one opponent intervention per card")
    cases, scripts, results = [], [], []
    for us, foe, seed, seat, script in cards:
        if seat not in (0, 1):
            raise ValueError("Expected seat 0 or 1")
        cases.append((foe, us, seed) if seat else (us, foe, seed))
        plan = {tuple(entry[:3]): (i, entry[3]) for i, entry in enumerate(script)}
        if len(plan) != len(script):
            raise ValueError("Duplicate instruction for the same decision")
        scripts.append(plan)
        results.append({"steps": [], "matched": [], "replayable": True})
    batch = ninjask.Batch(dex, len(cards))
    batch.turn_limit = 120
    batch.reset_many(list(range(len(cards))), *map(list, zip(*cases, strict=True)))
    denied = {}
    while not all(batch.dones()):
        obs = unpack_rich_obs(observe_batch(batch, True, pilot.v), pilot.v)
        if not obs["n"]:
            raise RuntimeError("Unfinished game without decisions")
        logits = pilot.forward(obs)[0]
        pending, picks = [], []
        for row, (g, seat) in enumerate(obs["who"].tolist()):
            legal = options(batch.battle(g), f"p{seat + 1}")
            lo, hi = obs["offsets"][row : row + 2]
            scores = logits[lo:hi]
            if len(legal) != len(scores):
                raise RuntimeError("Engine and model legal actions differ")
            for j, entry in enumerate(legal):
                if entry[3] in denied.get((g, seat), ()):
                    scores[j] = -np.inf
            if not np.isfinite(scores).any():
                raise RuntimeError("No executable action")
            pick = int(scores.argmax())
            ours = seat == cards[g][3]
            target = scripts[g].pop(tuple(legal[0][:3]), None) if ours else None
            if (
                target
                and permit
                and not permit(legal[pick], seat, batch.battle(g).log("spectator", 0))
            ):
                target = None
            if not ours and replies is not None:
                for entry in replies[g]:
                    if entry in legal and np.isfinite(scores[legal.index(entry)]):
                        pick = legal.index(entry)
                        break
            matched = None
            if target and (not ordered or target[0] == len(results[g]["matched"])):
                choices = [j for j, entry in enumerate(legal) if entry[3] == target[1]]
                if len(choices) == 1 and np.isfinite(scores[choices[0]]):
                    pick, matched = choices[0], target[0]
            pending.append((g, seat, legal[pick], matched))
            picks.append(pick)
        steps = {}
        for (g, seat, entry, matched), flag in zip(pending, batch.step(picks), strict=True):
            if flag & 1:
                denied.setdefault((g, seat), set()).add(entry[3])
                results[g]["replayable"] = False
                continue
            denied.pop((g, seat), None)
            step = steps.setdefault(g, [None, None])
            step[int(seat != cards[g][3])] = entry
            if matched is not None:
                results[g]["matched"].append(matched)
        for g, step in steps.items():
            results[g]["steps"].append(step)
    for i, result in enumerate(results):
        winner = batch.winner(i)
        if winner is None:
            result["score"] = 0.5 if batch.battle(i).ended else None
        else:
            result["score"] = float(winner == f"p{cards[i][3] + 1}")
    return results
