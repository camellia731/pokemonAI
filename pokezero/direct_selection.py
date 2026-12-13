"""One matched nomination per lane and opponent. Only the screen sees anchors."""

import random
from collections import Counter, defaultdict
from itertools import combinations, repeat

import numpy as np
from scipy.optimize import linear_sum_assignment

from pokezero import cycle_decision as decision
from pokezero.cycle_schedule import spec
from pokezero.teams import parse_packed_team

LANES = ("exploit", "explore")


def nominate(values, origins):
    """Maximize total preview value. Every explore species is used exactly once."""
    v = np.asarray(values)
    if (
        v.ndim != 2
        or not v.shape[1]
        or v.shape[0] != len(origins)
        or not ((v >= 0) & (v <= 1)).all()
    ):
        raise ValueError(
            "Expected a probability for each candidate and league opponent"
        )
    simple, groups = [], defaultdict(list)
    for i, o in enumerate(origins):
        slots = o["slots"]
        if len(set(slots)) != len(slots) or not all(
            type(j) is int and 0 <= j < 6 for j in slots
        ):
            raise ValueError("Invalid proposal slots")
        if o["kind"] == "exploit" and len(o["slots"]) == 1:
            simple.append(i)
        elif o["kind"] == "explore" and len(set(o["slots"])) == 3 and o["species"]:
            groups[o["species"]].append(i)
        else:
            raise ValueError("Invalid proposal")
    n = v.shape[1]
    if len(simple) < n or len(groups) != n:
        raise ValueError(
            "Need a full slate of distinct candidates and exploration species"
        )
    # Only the best completion of each species for this particular opponent
    # can improve a feasible assignment. No species can displace another.
    best = np.stack([np.asarray(ids)[v[ids].argmax(axis=0)] for ids in groups.values()])
    targets = np.arange(n)

    def assign(matrix):
        return linear_sum_assignment(matrix.T, maximize=True)[1]

    return {
        "exploit": np.asarray(simple)[assign(v[simple])].tolist(),
        "explore": best[assign(v[best, targets]), targets].tolist(),
    }


def entrants(plan):
    return {f"c{i}": plan["pool"][i] for k in LANES for i in plan["picks"][k]}


def contests(plan, seed):
    """Commit a lane-neutral tie order and the seat contested by every nominee."""

    def public(team):
        return sorted(m.species for m in parse_packed_team(team))

    league = list(plan["targets"])
    weights = dict(zip(league, plan["p"], strict=True))
    teams = entrants(plan)
    order = sorted(teams, key=teams.get)
    random.Random(f"direct-ties:{seed}").shuffle(order)
    current = {k: public(v) for k, v in plan["targets"].items()}
    result = []
    for tag in order:
        parent = f"league{plan['origins'][int(tag[1:])]['parent']}"
        roster = public(teams[tag])
        same = [k for k in league if roster == current[k]]
        incumbent = parent if parent in same else min(same or league, key=weights.get)
        result.append([tag, incumbent])
    return result


def schedule(plan, budget, panel):
    """Use the legacy streams to support equal-seed retrospective comparisons."""
    tags = list(plan["targets"])
    picks = plan["picks"]
    seed = budget["seed"]

    def rng(name):
        return random.Random(f"league-{name}:{seed}")

    def numbers(r, count):
        return r.sample(range(1, 2**31), count)

    count = len(tags) * budget["screen_pairs"]
    seeds = numbers(random.Random(f"proposal-screen:{seed}"), count)
    result = {
        "screen": [
            [f"c{picks[lane][i % len(tags)]}", tags[i % len(tags)], s]
            for i, s in enumerate(seeds)
            for lane in LANES
        ]
    }
    for phase in ("selection", "confirm", "joint"):
        r = random.Random(f"joint:{seed}") if phase == "joint" else rng(phase)
        count = budget["selection_pairs" if phase == "selection" else "confirm_pairs"]
        seeds = numbers(r, count)
        result[phase] = [
            list(x)
            for x in zip(
                r.choices(tags, weights=plan["p"], k=count), seeds, strict=True
            )
        ]
    panel_pairs = budget["player_pairs"]
    result["player"] = [
        [f"test{2 * (i // panel_pairs)}", f"test{2 * (i // panel_pairs) + 1}", s]
        for i, s in enumerate(numbers(rng("player"), len(panel) // 2 * panel_pairs))
    ]
    pairs = [
        p for p in combinations(tags, 2) for _ in repeat(None, budget["payoff_pairs"])
    ]
    result["payoff"] = [
        [a, b, s]
        for (a, b), s in zip(pairs, numbers(rng("payoff"), len(pairs)), strict=True)
    ]
    used = set()
    for phase, rows in result.items():
        seeds = {row[-1] for row in rows}
        if used.intersection(seeds) or (
            len(seeds) * (2 if phase == "screen" else 1) != len(rows)
        ):
            raise ValueError("Trial seeds overlap")
        used.update(seeds)
    return result


def screen(plan, draws):
    req = spec(
        "screen", plan["hashes"], plan["targets"] | entrants(plan), draws["screen"]
    )
    req["anchors"] = {
        f"c{i}": plan["origins"][i]["slots"] for i in plan["picks"]["explore"]
    }
    return req


def choose(plan, draws, runner):
    """Common opposition for all 40 teams. The prior screen is not a second gate."""
    teams = entrants(plan)
    cards = [[a, b, s] for b, s in draws["selection"] for a in teams]
    req = spec("selection", plan["hashes"], plan["targets"] | teams, cards)
    rows = runner.job(req)
    panel = decision._panel(req, rows, "selection")
    scores = {a: sum(v.values()) for a, v in panel.items()}
    if "contests" in plan:
        candidate, incumbent = max(plan["contests"], key=lambda pair: scores[pair[0]])
    else:
        # Retain the original frozen comparison's tie order and replacement test.
        candidate = min(scores, key=lambda a: (-scores[a], int(a[1:])))
        incumbent = f"league{int(np.argmin(plan['p']))}"
    return (
        {
            "candidate": candidate,
            "incumbent": incumbent,
            "scores": scores,
        },
        req,
        rows,
    )


def confirm(
    plan, draws, runner, finalist, alpha, *, phase="confirm", source=None, hashes=None
):
    fixed = {key: finalist[key] for key in ("candidate", "incumbent")}
    name = fixed["candidate"]
    teams = plan["targets"] | {name: entrants(plan)[name]}
    cards = [[a, b, s] for b, s in draws[phase] for a in fixed.values()]
    req = spec(phase, hashes or plan["hashes"], teams, cards)
    rows = runner.job(req, source=source)
    return decision.admission(req | {"phase": "confirm"}, rows, **fixed, alpha=alpha)


def stats(plan, req, rows):
    """Per-decision exposure counters. No credit for unseen slots or cutoffs."""
    decision.validate(req, rows)
    result = {}
    for a in entrants(plan):
        info = plan["origins"][int(a[1:])]
        result[a] = {
            "kind": info["kind"],
            "species": info["species"],
            "parent": info["parent"],
            "slots": info["slots"],
            "played": 0,
            "points": 0.0,
            "cutoffs": 0,
            "together": 0,
            "together_points": 0.0,
            "anchor_added": 0,
            "exposures": [0] * 6,
            "slot_points": [0.0] * 6,
        }
    for (a, _, _), r in zip(req["cards"], rows, strict=True):
        z = result[a]
        if a in req.get("anchors", {}):
            added = r["anchor_added"]
            if len(added) != 2 or not all(type(v) is bool for v in added):
                raise ValueError("Invalid preview trace")
            z["anchor_added"] += sum(added)
        for slots, score, done in zip(
            r["brought"][0], r["scores"], r["completed"], strict=True
        ):
            if not done:
                z["cutoffs"] += 1
                continue
            z["played"] += 1
            z["points"] += score
            if set(z["slots"]) <= set(slots):
                z["together"] += 1
                z["together_points"] += score
            for slot in slots:
                z["exposures"][slot] += 1
                z["slot_points"][slot] += score
    return result


def teachers(screen_stats, selection_stats):
    """Require a winning team and a winning record when the individual was brought.
    Screen and common opponents are both counted. No confirmation or test outcomes.
    """
    keep = {}
    for a, x in screen_stats.items():
        y = selection_stats[a]
        if (
            x["cutoffs"]
            or y["cutoffs"]
            or 2 * (x["points"] + y["points"]) <= x["played"] + y["played"]
        ):
            continue
        slots = [
            i
            for i in x["slots"]
            if 2 * (x["slot_points"][i] + y["slot_points"][i])
            > x["exposures"][i] + y["exposures"][i]
        ]
        if slots:
            keep[a] = slots
    return keep


def breadth(plan, req, rows):
    """Count public unordered trios, with no strategy labels."""

    def species(team):
        return [m.species for m in parse_packed_team(team)]

    incumbents = {
        trio for t in plan["history"] for trio in combinations(sorted(species(t)), 3)
    }
    seen = Counter()
    for (a, _, _), r in zip(req["cards"], rows, strict=True):
        mons = species(req["teams"][a])
        for slots in r["brought"][0]:
            seen[tuple(sorted(mons[i] for i in slots))] += 1
    return {
        "games": seen.total(),
        "trios": len(seen),
        "new_trios": len(seen.keys() - incumbents),
        "new_games": sum(n for t, n in seen.items() if t not in incumbents),
    }
