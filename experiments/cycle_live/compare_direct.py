"""Compare the two frozen drafting runs without executing or modifying either."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from pokezero.teams import parse_packed_team

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "artifacts/phase4/league_cycle/runs/003"
NEW = ROOT / "artifacts/phase4/direct_comparison/runs/paired003"
HISTORICAL = ROOT / "experiments/dual_proposal/results/plan.json"


def _read(path, digest=None):
    raw = path.read_bytes()
    if digest is not None and hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Digest mismatch: {path}")
    return json.loads(raw)


def _forms(team):
    return [m.species for m in parse_packed_team(team)]


def _breadth(teams):
    lineups = [tuple(sorted(_forms(t))) for t in teams]
    return {
        "teams": len(lineups),
        "sixes": len(set(lineups)),
        "forms": len({m for row in lineups for m in row}),
        "possible_trios": len(
            {t for row in lineups for t in combinations(row, 3)}
        ),
    }


def _trio(names, slots):
    if len(slots) != 3 or len(set(slots)) != 3 or not set(slots) <= set(range(6)):
        raise ValueError("Invalid three-slot selection")
    return tuple(sorted(names[i] for i in slots))


def _roster(teams, historical):
    forms = {m for t in teams for m in _forms(t)}
    return _breadth(teams) | {"historical139": len(forms & historical)}


def _stats(rows, origins, pool, known, historical):
    """Count only candidate-side games. Novelty refers to all possible incumbent trios."""
    by_tag = defaultdict(Counter)
    trios, brought, used_slots = set(), set(), set()
    totals = Counter()
    for tag, slots, score, done, added in rows:
        names, origin = pool[tag], origins[tag]
        trio = _trio(names, slots)
        changed = origin["slots"]
        trios.add(trio)
        brought.update(trio)
        used_slots.update((tag, i) for i in slots)
        flags = {
            "all": True,
            "novel": trio not in known,
            "historical139": bool(historical.intersection(trio)),
            "all_changed": set(changed) <= set(slots),
        }
        if origin["kind"] == "explore":
            if origin["anchor"] != names[changed[0]]:
                raise ValueError("Wrong designated species")
            flags.update(
                anchor=changed[0] in slots,
                trio_added=added,
                added_and_played=added and flags["all_changed"],
                added_and_anchor=added and changed[0] in slots,
            )
        for key, yes in flags.items():
            for counter in (totals, by_tag[tag]):
                counter[key] += int(yes)
                counter[key + "_wins"] += int(yes and score == 1 and done)
        totals["cutoffs"] += int(not done)
    nominated = {x for t in by_tag for x in pool[t]}
    out = {
        "teams": len(by_tag),
        "sixes": len({tuple(sorted(pool[t])) for t in by_tag}),
        "forms": len(nominated),
        "forms_brought": len(brought),
        "historical139_forms": len(nominated & historical),
        "historical139_brought": sorted(brought & historical),
        "trios": len(trios),
        "novel_trios": len(trios - known),
        **totals,
        "never_all_changed": sum(not r["all_changed"] for r in by_tag.values()),
        "unused_changed_slots": sum(
            (tag, i) not in used_slots for tag in by_tag for i in origins[tag]["slots"]
        ),
    }
    explore = [t for t in by_tag if origins[t]["kind"] == "explore"]
    if explore:
        out["zero_anchor"] = sorted(
            origins[t]["anchor"] for t in explore if not by_tag[t]["anchor"]
        )
        out["zero_anchor_count"] = len(out["zero_anchor"])
        # Descriptive example only. Rank by wins minus losses with the anchor brought.
        leaders = [
            t
            for t in explore
            if all(2 * by_tag[t][k + "_wins"] > by_tag[t][k] for k in ("anchor", "all"))
        ]
        if leaders:
            t = max(
                leaders,
                key=lambda t: 2 * by_tag[t]["anchor_wins"] - by_tag[t]["anchor"],
            )
            out["example"] = {
                "tag": t,
                "form": origins[t]["anchor"],
                "changed": [pool[t][i] for i in origins[t]["slots"]],
                **by_tag[t],
            }
    return out


def _practice(path, data, digest):
    games = data["training_schedule"]
    teams = {team: _forms(team) for a, b, _ in games for team in (a, b)}
    result = {
        "games": len(games),
        "teams": len(teams),
        "public_mirrors": sum(
            sorted(teams[a]) == sorted(teams[b]) for a, b, _ in games
        ),
    }
    job = path / "jobs/train"
    if (job / "result/metrics.json").exists():
        if _read(job / "request.json")["manifest"] != digest:
            raise ValueError("Training input changed")
        receipt = _read(job / "result/receipt.json")
        metrics = _read(job / "result/metrics.json", receipt["outputs"]["metrics.json"])
        trios = Counter()
        practice = Counter()
        for (a, b, seed), game in zip(
            games, metrics["collect"]["scheduled_results"], strict=True
        ):
            if seed != game["seed"]:
                raise ValueError("Practice schedule mismatch")
            for tag, side in ((a, "p1"), (b, "p2")):
                brought = game[side + "_brought"]
                trios[_trio(teams[tag], brought)] += 1
                if tag in data.get("preview_anchors", {}):
                    slots = data["preview_anchors"][tag]
                    added = game[side + "_anchor_added"]
                    practice["explore_games"] += 1
                    practice["anchor"] += slots[0] in brought
                    practice["together"] += set(slots) <= set(brought)
                    practice["trio_added"] += added
                    practice["added_and_played"] += added and set(slots) <= set(brought)
        result.update(selections=trios.total(), trios=len(trios))
        result.update(practice)
    return result


def _run(path, historical):
    inputs = _read(path / "trial.json")["inputs"]

    def frozen(file):
        return _read(path / file, inputs[file])

    plan, draws = frozen("prepared/plan.json"), frozen("draws.json")
    screen = frozen("prepared/screen.json")
    if "screen" in draws and draws["screen"] != screen["cards"]:
        raise ValueError("Mismatched screen draw")
    draws["screen"] = [row[1:] for row in screen["cards"]]
    for key, file in (
        ("player", "player.pt"),
        ("format_json", "fmt.json"),
        ("embeddings", "target.npz"),
    ):
        if (
            hashlib.sha256((path / "inputs" / file).read_bytes()).hexdigest()
            != plan["hashes"][key]
        ):
            raise ValueError("Changed battle input")
    origin = plan.get("origins")
    if not origin:
        origin = [
            {"kind": "legacy", "slots": [slot]}
            for _, slot in _read(path / "origins.json")
        ]
    tags = {a for a, _, _ in screen["cards"]}
    origins = {t: origin[int(t[1:])] for t in tags}
    pool = {t: _forms(plan["pool"][int(t[1:])]) for t in tags}
    known = {x for t in plan["history"] for x in combinations(sorted(_forms(t)), 3)}
    result = {
        "pool": _roster(plan["pool"], historical),
        "nominees": _roster([screen["teams"][t] for t in sorted(tags)], historical),
        "practice": _practice(
            path, frozen("prepared/practice.json"), inputs["prepared/practice.json"]
        ),
    }
    phases = {}
    for name in ("screen", "selection", "confirm"):
        job = path / "jobs" / name
        if not (job / "request.json").exists():
            continue
        raw = (job / "request.json").read_bytes()
        req = json.loads(raw)
        if (
            req["phase"] != name
            or req["hashes"] != plan["hashes"]
            or req["worlds"] != 6
            or (name == "screen" and req != screen)
            or (name != "screen" and "anchors" in req)
        ):
            raise ValueError(f"Mismatched {name} request")
        pairs = []
        for a, b, s in req["cards"]:
            expected = (
                plan["pool"][int(a[1:])] if a.startswith("c") else plan["targets"][a]
            )
            if req["teams"][a] != expected or req["teams"][b] != plan["targets"][b]:
                raise ValueError("Mismatched packed teams")
            pairs.append((b, s))
        if name != "screen" and list(dict.fromkeys(pairs)) != list(
            map(tuple, draws[name])
        ):
            raise ValueError("Wrong opponent or seed")
        if name != "screen":
            entrants = {a for a, _, _ in req["cards"]}
            if {tuple(c) for c in req["cards"]} != {
                (a, b, s) for a in entrants for b, s in draws[name]
            } or len(req["cards"]) != len(entrants) * len(draws[name]):
                raise ValueError("Uneven candidate coverage")
        if not (job / "result/scores.json").exists():
            continue
        receipt = _read(job / "result/receipt.json")
        scores = _read(job / "result/scores.json", receipt["outputs"]["scores.json"])
        if (
            hashlib.sha256(raw).hexdigest() != scores["sha256"]
            or scores["sha256"] != receipt["inputs"]["request.json"]
        ):
            raise ValueError("Scores belong to another request")
        rows = phases[name] = []
        for i, ((a, _, seed), record) in enumerate(
            zip(req["cards"], scores["records"], strict=True)
        ):
            if (
                i != record["id"]
                or record["seed"] != seed
                or len(record["scores"]) != 2
            ):
                raise ValueError("Missing or mismatched card")
            if not a.startswith("c"):
                continue
            anchored = name == "screen" and origins[a]["kind"] == "explore"
            if anchored != ("anchor_added" in record) or (
                anchored and req["anchors"][a] != origins[a]["slots"]
            ):
                raise ValueError("Missing or incorrect anchor trace")
            for seat in zip(
                record["brought"][0],
                record["scores"],
                record["completed"],
                record.get("anchor_added", [False, False]),
                strict=True,
            ):
                rows.append((a, *seat))
    if "selection" in phases and "screen" in phases:
        phases["screen_plus_selection"] = phases["screen"] + phases["selection"]
    for phase, rows in phases.items():
        result[phase] = _stats(rows, origins, pool, known, historical)
        if "origins" in plan:
            for kind in ("exploit", "explore"):
                subset = [r for r in rows if origins[r[0]]["kind"] == kind]
                if subset:
                    result[phase][kind] = _stats(
                        subset, origins, pool, known, historical
                    )
    return result, plan, draws


def _draft_audit(base, plan, path):
    from pokezero.cycle_candidates import _sets

    trained = _read(path / "teachers.json")
    saved = {m for t in base["pool"] + base["history"] for m in _sets(t)}
    all_slots = Counter()
    for lane, picks in plan["picks"].items():
        for i in picks:
            slots = plan["origins"][i]["slots"]
            for j in slots:
                new = _sets(plan["pool"][i])[j] not in saved
                teacher = j in trained.get(f"c{i}", [])
                all_slots["changed_slots"] += 1
                all_slots["new_slots_vs_previous_pool"] += new
                all_slots["taught"] += teacher
                all_slots["new_taught"] += teacher and new
                all_slots["anchor_taught"] += (
                    teacher and lane == "explore" and j == slots[0]
                )
    return dict(all_slots)


def _paired(old, new):
    from pokezero.cycle_decision import _sign_flip

    def legs(path):
        rows = _read(path / "jobs/confirm/result/scores.json")["records"]
        return [sum(r["scores"]) for r in rows[::2]], [
            v for r in rows[1::2] for v in r["scores"]
        ]

    a, c = legs(old)
    b, d = legs(new)
    return {
        "old_wins": sum(a),
        "new_wins": sum(b),
        "candidate_p": _sign_flip([y - x for x, y in zip(a, b, strict=True)]),
        "incumbent_trials": len(c),
        "incumbent_flips": sum(x != y for x, y in zip(c, d, strict=True)),
    }


def compare(old=OLD, new=NEW):
    historical = set(_read(HISTORICAL)["construction"]["generated_forms"])
    before, base, old_draws = _run(old, historical)
    after, plan, draws = _run(new, historical)
    if len(historical) != 139 or any(
        base[k] != plan[k] for k in ("history", "targets", "hashes", "p")
    ):
        raise ValueError("Different leagues, players or target distributions")
    alignment = {"same_player_and_rules": True, "same_packed_targets_and_weights": True}
    for phase in ("screen", "selection", "confirm"):
        a, b = old_draws[phase], draws[phase]
        pairs = list(zip(a[: len(b)], b, strict=True))
        alignment[phase] = {
            "old_rows": len(a),
            "new_rows": len(b),
            "same_seed": sum(x[1] == y[1] for x, y in pairs),
            "same_target_seed": sum(x == y for x, y in pairs),
            "both_scored": phase in before and phase in after,
        }
        if phase == "selection":
            alignment[phase]["opponents"] = [[x[0], y[0]] for x, y in pairs]
    if (new / "teachers.json").is_file():
        after["draft"] = _draft_audit(base, plan, new)
    if (
        alignment["confirm"]["both_scored"]
        and old_draws["confirm"] == draws["confirm"]
        and _read(old / "team.json")["incumbent"]
        == _read(new / "team.json")["incumbent"]
    ):
        alignment["confirm"].update(_paired(old, new))
    return {"alignment": alignment, "before": before, "after": after}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--old", type=Path, default=OLD)
    cli.add_argument("--new", type=Path, default=NEW)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    result = json.dumps(compare(args.old, args.new), indent=2)
    if args.output:
        if any(
            args.output.resolve().is_relative_to(p.resolve())
            for p in (args.old, args.new)
        ):
            cli.error("Choose an output outside the frozen run folders")
        args.output.write_text(result + "\n", encoding="utf8")
    else:
        print(result)
