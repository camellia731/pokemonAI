"""Recommend legal teams by transferring complete, tested selections. Never promotes."""

import argparse
import time
from itertools import combinations
from pathlib import Path

import numpy as np

import ninjask
from pokezero.cycle_candidates import _check_roster, _legal, _probabilities, _sets
from pokezero.cycle_runner import (
    SEARCH_REVISION,
    digest,
    files_at,
    freeze,
    hashes,
    read,
)
from pokezero.direct_draft import complete_team
from pokezero.lineup_search import LineupSearch
from pokezero.model import load_checkpoint
from pokezero.pilot_replay import Pilot
from pokezero.teams import FormatHelper


def _members(sets, order):
    if (
        not isinstance(order, str)
        or len(order) != 3
        or len(set(order)) != 3
        or not set(order) <= set("123456")
    ):
        raise ValueError("Invalid lineup")
    return [sets[int(s) - 1] for s in order]


def _order(sets, trio):
    lead, a, b = [str(sets.index(m) + 1) for m in trio]
    return lead + min(a, b) + max(a, b)


def integrate(helper, parent, plans):
    """Pack the union of (packed six, lead + two reserves) into one legal six.

    Preserve the parent's slot order where possible. Return the translated
    selections with their leads intact, or None for incompatible plans.
    """
    _check_roster([parent])
    if not plans:
        raise ValueError("Expected at least one lineup")
    original = _sets(parent)
    parts = dict(zip(original, parent.split("]"), strict=True))
    triples = []
    for team, order in plans:
        _check_roster([team])
        members = _sets(team)
        for m, raw in zip(members, team.split("]"), strict=True):
            parts.setdefault(m, raw)
        triples.append(_members(members, order))
    required = list(dict.fromkeys(m for t in triples for m in t))
    if len(required) > 6:
        return None

    def base(m):
        return helper.base_species_key(m[0])

    if len(set(map(base, required))) != len(required):
        return None

    # Retain as many original sets as possible, including the unseen bench.
    spare = [m for m in parts if m not in required]
    for n in range(min(6 - len(required), sum(m in original for m in spare)), -1, -1):
        for keep in combinations([m for m in spare if m in original], n):
            for fill in combinations(
                [m for m in spare if m not in original], 6 - len(required) - n
            ):
                pool = required + list(keep) + list(fill)
                by_species = {base(m): m for m in pool}
                if len(by_species) != 6:
                    continue
                six = [by_species.pop(base(m), None) for m in original]
                vacancies = iter(by_species.values())
                six = [m if m is not None else next(vacancies) for m in six]
                team = "]".join(parts[m] for m in six)
                if _legal(helper, team, six):
                    return team, [_order(six, trio) for trio in triples]
    return None


def priorities(league, table):
    """Rank one parent per target. Old game outcomes only set the research order."""
    history = league["history"]
    _check_roster(history)
    p = _probabilities(league["p"])
    if (
        p.shape != (len(history),)
        or not np.isclose(p.sum(), 1)
        or table["history"] != history
        or table["hashes"] != league["hashes"]
        or table["worlds"] != 6
    ):
        raise ValueError("Payoffs do not match the league")
    best = {}
    for (i, j), row in zip(
        combinations(range(len(p)), 2), table["series"], strict=True
    ):
        if (i, j) != (row["i"], row["j"]):
            raise ValueError("Invalid payoff order")
        scores = _probabilities([v for v in row["scores"] if v is not None])
        if not len(scores):
            continue
        for parent, target, loss in [(i, j, 1 - scores.mean()), (j, i, scores.mean())]:
            risk = float(p[target] * loss)
            if risk > 0 and (target not in best or risk > best[target]["risk"]):
                best[target] = {"parent": parent, "target": target, "risk": risk}
    return sorted(best.values(), key=lambda x: -x["risk"])


def _map_orders(source, orders, dest):
    """An unavailable exact set invalidates the entire lineup on this roster."""
    before, after = _sets(source), _sets(dest)
    for order in orders:
        trio = _members(before, order)
        if all(m in after for m in trio):
            yield _order(after, trio)


def combine(helper, parent, protected, old, donor, plan):
    """Retain the protected selection and compatible old plans, including zero mass."""
    plans = [(parent, protected), (donor, plan)]
    for order in old:
        if (
            order != protected
            and integrate(helper, parent, plans + [(parent, order)]) is not None
        ):
            plans.append((parent, order))
    merged = integrate(helper, parent, plans)
    if merged is None:
        raise ValueError("Proposed team cannot realize its own lineups")
    packed, mapped = merged
    if set(_sets(packed)) == set(_sets(donor)):
        mapped = list(_map_orders(packed, mapped, donor))
        packed = donor
    return packed, mapped, plans


def transplant(source, target, matrix):
    """Hold the selected sets and probabilities fixed. Use only target payoffs."""
    policy = [
        (r, x) for r, x in zip(source["rows"], source["own"], strict=True) if x > 0
    ]
    rows, weights = zip(*policy, strict=True)
    orders = list(_map_orders(source["team"], rows, target["team"]))
    if len(orders) != len(rows) or not set(orders) <= set(target["rows"]):
        return None
    scores = (
        np.asarray(weights)
        @ np.asarray(matrix)[[target["rows"].index(r) for r in orders]]
    )
    return {"rows": orders, "scores": scores.tolist(), "worst": float(scores.min())}


def _audit(game, fit, cols, seed, pairs):
    """Score the frozen mixture against each known response; never optimize on audit."""
    table = game.measure(fit["rows"], cols, seed=seed, pairs=pairs)
    x = np.asarray(fit["own"])
    score = x @ table["matrix"]
    widths = [s.count("X") / (4 * pairs) for s in table["games"]]
    radius = x @ np.reshape(widths, np.shape(table["matrix"]))
    return {
        "seed": seed,
        "pairs": pairs,
        "cols": cols,
        "scores": score.tolist(),
        "worst": float(min(score)),
        "low": float(min(score - radius)),
        "high": float(min(score + radius)),
    }


def _recommend(fits, audits, changes, *, incomplete=False):
    # Nominate once on the fit panel. An audit cannot pick a different runner-up.
    choice = max(changes, key=lambda k: (fits[k]["value"], -changes[k]))
    new = audits[choice]
    # Require improvement over BOTH controls; no re-fitting on the audit.
    old = {
        k: max(audits[label][k] for label in ("parent", "initial"))
        for k in ("low", "high")
    }
    if incomplete:
        status = "unresolved"
    elif new["low"] > old["high"] and not np.isclose(new["low"], old["high"]):
        status = "improved"
    elif new["high"] <= old["low"] or np.isclose(new["high"], old["low"]):
        status = "not_improved"
    else:
        status = "unresolved"
    return {
        "challenger": choice,
        "audit_status": status,
        "recommendation": choice if status == "improved" else "parent",
    }


def _panel(seed, pairs, audit_pairs, check_seed, previous):
    """Prevent prior results from informing a nominally independent audit."""
    if type(seed) is not int:
        raise ValueError("Expected an integer seed")
    start = seed + 2 * pairs
    check = start if check_seed is None else check_seed
    if (
        type(check) is not int
        or seed < 0
        or check < start
        or check + pairs + audit_pairs > 2**31
    ):
        raise ValueError("Invalid or overlapping seed ranges")
    if previous:
        used = {s for row in previous["measurements"] for _, _, s, _ in row["cards"]}
        if any(
            seed <= s < start or check <= s < check + pairs + audit_pairs for s in used
        ):
            raise ValueError("Choose fresh seeds when importing earlier hypotheses")
    return check


def research(
    league,
    files,
    drafter,
    task,
    *,
    seed,
    proposals,
    rounds,
    pairs,
    audit_pairs,
    check_seed=None,
    previous=None,
):
    """One bounded research question, independent of league admission and training."""
    if any(
        type(x) is not int or x < 1 for x in (proposals, rounds, pairs, audit_pairs)
    ):
        raise ValueError("Expected positive research budgets")
    check_seed = _panel(seed, pairs, audit_pairs, check_seed, previous)
    if hashes(files) != league["hashes"]:
        raise ValueError("Model, format or embedding mismatch")
    history = league["history"]
    parent, foe = (history[task[k]] for k in ("parent", "target"))
    dex = ninjask.Dex.load(str(files["format_json"]))
    helper = FormatHelper(read(files["format_json"]), dex=dex)
    pilot = Pilot(
        load_checkpoint(
            files["player"], map_location="cpu", npz_path=files["embeddings"]
        )[0]
    )
    games = {}

    def engine(team):
        if team not in games:
            games[team] = LineupSearch(dex, pilot, team, foe)
        return games[team]

    # Import hypotheses only, never a previous payoff. Match complete sets, not slot numbers.
    hypotheses = []
    opponents = []
    if previous:
        for label, t in previous["teams"].items():
            prior = previous["fits"][label]
            hypotheses.extend(_map_orders(t, prior["rows"], parent))
            cols = previous["audits"][label].get("cols", prior["cols"])
            opponents.extend(_map_orders(previous["opponent"], cols, foe))
    budget = {"seed": seed, "pairs": pairs, "rounds": rounds}
    initial = engine(parent).solve(**budget, rows=hypotheses, cols=opponents)
    old = initial["rows"]
    protected = old[int(np.argmax(initial["own"]))]
    slots = [i for i in range(6) if str(i + 1) not in protected]
    pool, _, _ = complete_team(
        history,
        files,
        drafter,
        parent=task["parent"],
        slots=slots,
        seed=seed,
        proposals=proposals,
    )
    targets, weights = zip(
        *[
            (c, w)
            for c, w in zip(initial["cols"], initial["foe"], strict=True)
            if w > 0
        ],
        strict=True,
    )
    # A win against a restricted mixture may already be available to the parent.
    g = engine(parent)
    control = g.measure(g.ranked_rows, targets, seed=seed, pairs=pairs)
    existing = np.asarray(control["matrix"]) @ weights
    proposals_log = []
    for team in pool:
        g = engine(team)
        # Search all 60 legal lineups. The retained trio is a control, not an invention.
        screen = g.measure(g.ranked_rows, targets, seed=seed, pairs=pairs)
        scores = np.asarray(screen["matrix"]) @ weights
        unchanged = set(_map_orders(parent, g.orders, team))
        idx = max(
            (i for i, t in enumerate(screen["rows"]) if t not in unchanged),
            key=scores.__getitem__,
        )
        proposals_log.append(
            {
                "team": team,
                "order": screen["rows"][idx],
                "advantage": float(scores[idx] - initial["value"]),
                "over_parent_best": float(scores[idx] - existing.max()),
            }
        )
    best = max(proposals_log, key=lambda x: x["advantage"])
    donor, plan = best["team"], best["order"]
    packed, mapped, plans = combine(helper, parent, protected, old, donor, plan)
    teams = {"parent": parent, "donor": donor}
    if packed != donor:
        teams["merged"] = packed

    # Close each game on the same starting counterexamples. Share only
    # opponent orders across games, never scores or private player features.
    expanded = {}
    for name, team in teams.items():
        rows = list(_map_orders(parent, old, team)) + list(
            _map_orders(donor, [plan], team)
        )
        if previous and team != parent:
            for k, t in previous["teams"].items():
                rows.extend(_map_orders(t, previous["fits"][k]["rows"], team))
        expanded[name] = engine(team).solve(**budget, rows=rows, cols=initial["cols"])
    cols = list(dict.fromkeys(c for t in expanded.values() for c in t["cols"]))
    fit_seed = seed + pairs
    fits = {
        k: engine(team).measure(expanded[k]["rows"], cols, seed=fit_seed, pairs=pairs)
        for k, team in teams.items()
    }
    # The refit can change the mixture. Test fresh best replies to the
    # actual frozen mixtures, then face the union on another seed panel.
    locked = fits | {"initial": initial}
    evaluators = {k: engine(t) for k, t in teams.items()} | {"initial": engine(parent)}
    replies = {
        k: g.best_reply(locked[k], seed=check_seed, pairs=pairs)
        for k, g in evaluators.items()
    }
    panel = list(dict.fromkeys(cols + [r["col"] for r in replies.values()]))
    incomplete = any(g.unfinished for g in games.values())
    audits = {
        k: _audit(g, locked[k], panel, check_seed + pairs, audit_pairs)
        for k, g in evaluators.items()
    }
    changes = {
        k: len(set(_sets(t)) - set(_sets(parent)))
        for k, t in teams.items()
        if k != "parent"
    }
    return {
        "task": task,
        "opponent": foe,
        "teams": teams,
        "budget": budget
        | {
            "proposals": proposals,
            "audit_pairs": audit_pairs,
            "check_seed": check_seed,
        },
        "hashes": league["hashes"] | {"drafter": digest(drafter)},
        "engine": getattr(ninjask, "__version__", None),
        "engine_sha256": digest(Path(ninjask._core.__file__)),
        "search_revision": SEARCH_REVISION,
        "initial": initial,
        "parent_best": {
            "order": control["rows"][int(existing.argmax())],
            "score": float(existing.max()),
        },
        "proposals": proposals_log,
        "protected": protected,
        "transfers": [
            {"order": a, "source": "parent" if t == parent else "donor", "mapped": m}
            for (t, a), m in zip(plans, mapped, strict=True)
        ],
        "changes": changes,
        "fits": fits,
        "replies": replies,
        "audits": audits,
        **_recommend(fits, audits, changes, incomplete=incomplete),
        "games": sum(g.games for g in games.values()),
        "unfinished": sum(g.unfinished for g in games.values()),
        "measurements": [g.record() for g in games.values()],
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "drafter", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument(
        "--previous", type=Path, help="Reuse matching plans and counterexamples only"
    )
    cli.add_argument("--rank", type=int, default=0, help="Zero-based risk rank")
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument(
        "--check-seed", type=int, help="First fresh seed for final counterplay"
    )
    cli.add_argument("--proposals", type=int, default=3)
    cli.add_argument("--rounds", type=int, default=2)
    cli.add_argument("--pairs", type=int, default=1)
    cli.add_argument("--audit-pairs", type=int, default=4)
    args = cli.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    league = read(args.run / "next.json")
    tasks = priorities(league, read(args.run / "payoffs.json"))
    if not 0 <= args.rank < len(tasks):
        cli.error("No such research priority")
    task = tasks[args.rank]
    print("research", task, flush=True)
    start = time.perf_counter()
    data = research(
        league,
        files_at(args.run / "inputs"),
        args.drafter,
        task,
        seed=args.seed,
        check_seed=args.check_seed,
        proposals=args.proposals,
        rounds=args.rounds,
        pairs=args.pairs,
        audit_pairs=args.audit_pairs,
        previous=read(args.previous) if args.previous else None,
    )
    freeze(args.out, data)
    print(
        time.perf_counter() - start,
        {
            k: data[k]
            for k in ("games", "unfinished", "changes", "challenger", "audit_status")
        },
    )


if __name__ == "__main__":
    main()
