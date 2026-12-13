"""Train a candidate from new proposals, then score unseen proposals and old eliminations."""

from pathlib import Path

import numpy as np
import torch

import ninjask
from pokezero import direct_draft
from pokezero.cycle_runner import files_at, freeze, hashes, read
from pokezero.direct_player import _public
from pokezero.model import load_checkpoint
from pokezero.pilot_replay import Pilot, play
from pokezero.pilot_study import (
    compare_actions,
    describe,
    distill,
    dominated,
    first_change,
)

SOURCE = Path("artifacts/phase4/direct_comparison/runs/paired003")
PANELS = Path("experiments/cycle_live/inputs")
OUT = Path(__file__).parent / "results"
FILES = files_at(SOURCE / "inputs")


def load(path):
    return Pilot(
        load_checkpoint(path, map_location="cpu", npz_path=FILES["embeddings"])[0]
    )


def logits(model, node):
    with torch.no_grad():
        return model.net.policy_head2(torch.from_numpy(node.features)).numpy().flatten()


def design():
    old = read(SOURCE / "prepared/plan.json")
    report = read(SOURCE / "report.json")
    rejected = {
        f"c{i}": old["pool"][i]
        for picks in old["picks"].values()
        for i in picks
        if f"c{i}" != report["team"]["candidate"]
    }
    panels = [read(PANELS / name) for name in ("panel.json", "003/panel.json")]
    used = set(map(_public, old["history"] + old["pool"] + panels[0] + panels[1]))
    counts = report["counts"].copy()
    design = {"inputs": hashes(FILES), "former": rejected, "panels": panels}

    def propose(seed, num):
        pool, origins, _ = direct_draft.generate(
            old["history"],
            FILES,
            SOURCE / "inputs/drafter.pt",
            seed=seed,
            proposals=num,
            counts=counts,
        )
        rows = []
        for team, o in zip(pool, origins, strict=True):
            if o["kind"] != "explore":
                continue
            counts[o["species"]] = 1
            if _public(team) in used:
                continue
            used.add(_public(team))
            rows.append(
                {
                    "team": team,
                    "parent": old["history"][o["parent"]],
                    "species": o["species"],
                }
            )
        return rows

    design["train"] = propose(107101, 2)
    design["test"] = propose(107102, 1)
    a = set(map(_public, panels[0] + [x["team"] for x in design["train"]]))
    b = set(
        map(
            _public,
            panels[1] + [x["team"] for x in design["test"]] + list(rejected.values()),
        )
    )
    assert not a.intersection(b)
    freeze(OUT / "design.json", design)
    # The additional panel is disjoint even from the first evaluation.
    earlier = design["train"] + design["test"]
    counts = report["counts"].copy()
    counts.update({x["species"]: 1 for x in earlier})
    foes = [t for t in read(PANELS / "next/panel.json") if _public(t) not in used]
    used.update(map(_public, foes))
    fresh = [r["team"] for r in propose(107103, 2)]
    assert len(foes) >= 8 and fresh
    panel = {"teams": fresh, "opponents": foes}
    freeze(OUT / "fresh.json", panel)
    return design, panel


def pairs(teams, opponents, n, start):
    cards = []
    for i, t in enumerate(teams):
        for j in range(n):
            foe = opponents[(i + j) % len(opponents)]
            s = start + i * n + j
            cards.extend([(t, foe, s), (foe, t, s)])
    return cards


def study(dex, pilot, plan):
    rows = plan["train"]
    ref, child = [
        play(
            dex,
            pairs([x[k] for x in rows], plan["panels"][0], 2, 108000),
            pilot,
            capture=True,
        )
        for k in ("parent", "team")
    ]
    cases = [
        (i, n)
        for i, (a, b) in enumerate(zip(ref[1], child[1], strict=True))
        if (n := first_change(a, b)) is not None
    ]
    print("paired games, first changes", len(child[0]), len(cases), flush=True)
    examples, logs = [], []
    for start in range(0, len(cases), 16):
        group = cases[start : start + 16]
        seeds = [list(range(110000 + 4 * i, 110004 + 4 * i)) for i, _ in group]
        outcomes = compare_actions(pilot, [n for _, n in group], seeds)
        for (i, node), q, draws in zip(group, outcomes, seeds, strict=True):
            actor, choices = describe(node)
            row = {
                "game": i,
                "actor": actor,
                "turn": node.battle.turn,
                "choices": choices,
                "chosen": node.choice,
                "seeds": draws,
                "parent": ref[0][i],
                "child": child[0][i],
            }
            if np.isfinite(q).all():
                examples.append((node, q))
                row.update(scores=q.tolist(), bad=dominated(q).tolist())
            logs.append(row)
        print("compared", len(logs), flush=True)
    student, stats = distill(pilot, examples)

    assert all(logits(pilot, n).argmax() == n.choice for n, _ in examples)
    picked = iter([int(logits(student, n).argmax()) for n, _ in examples])
    for row in logs:
        if "bad" in row:
            row["student"] = next(picked)
    freeze(
        OUT / "branches.json",
        {"fit": stats, "parent": ref[0], "child": child[0], "rows": logs},
    )

    chosen = {id(n) for n, _ in examples}
    keep = [n for trace in child[1] for n in trace if id(n) not in chosen]
    retained, stats = distill(pilot, examples, preserve=keep)

    def pick(node):
        return int(logits(retained, node).argmax())

    stats["same_other"] = sum(pick(n) == n.choice for n in keep)
    stats["bad"] = sum(int(dominated(scores)[pick(n)]) for n, scores in examples)
    stats["norm"] = float(retained.net.policy_head2.weight.detach().norm())
    freeze(OUT / "retention.json", stats)
    return examples, keep, {"student": student, "retained": retained}


def audit(pilot, examples, keep, models):
    records = []
    for start in range(0, len(examples), 16):
        batch = examples[start : start + 16]
        seeds = [
            range(170000 + i * 8, 170008 + i * 8)
            for i in range(start, start + len(batch))
        ]
        scores = compare_actions(pilot, [n for n, _ in batch], seeds)
        for (node, old), q, draws in zip(batch, scores, seeds, strict=True):
            if not np.isfinite(q).all():
                raise ValueError("Incomplete comparison")
            # Only the old draws may select actions. Every continuation uses the old pilot.
            mask = dominated(old)
            picks = {
                "raw": node.choice,
                "filtered": int(np.where(mask, -np.inf, logits(pilot, node)).argmax()),
            }
            picks.update(
                {
                    key: int(logits(model, node).argmax())
                    for key, model in models.items()
                }
            )
            records.append(
                {
                    "picks": picks,
                    "flagged": bool(mask[node.choice]),
                    "seeds": list(draws),
                    "points": {k: float(q[:, j].sum()) for k, j in picks.items()},
                }
            )
        print(len(records), flush=True)
    report = {}
    for key in ("raw", "filtered", *models):
        changed = [r for r in records if r["picks"][key] != r["picks"]["raw"]]
        diff = [r["points"][key] - r["points"]["raw"] for r in changed]
        report[key] = {
            "points": sum(r["points"][key] for r in records),
            "flagged_points": sum(r["points"][key] for r in records if r["flagged"]),
            "changed": len(changed),
            "better": sum(d > 0 for d in diff),
            "worse": sum(d < 0 for d in diff),
        }
        if key in models:
            report[key]["other_changes"] = sum(
                int(logits(models[key], n).argmax() != n.choice) for n in keep
            )
    print(report)
    freeze(OUT / "audit.json", {"summary": report, "rows": records})


def scores(seq):
    return np.asarray([{"W": 1, "D": 0.5, "L": 0}[v] for v in seq])


def evaluate(dex, pilot, teams, opponents, start, models):
    cards = pairs(teams, opponents, 8, start)

    def play_all(model):
        return "".join(
            play(dex, cards[i : i + 128], model, foe=pilot)[0]
            for i in range(0, len(cards), 128)
        )

    # Use identical batch layouts for the original pilot and the students.
    baseline = play_all(Pilot(pilot.net))
    return {
        k: report((baseline, play_all(model)), len(teams))
        for k, model in models.items()
    }


def report(runs, count):
    paired = [
        (i, a, b)
        for i, (a, b) in enumerate(zip(*runs, strict=True))
        if "X" not in (a, b)
    ]
    diff = np.full(len(runs[0]), np.nan)
    ids, a, b = zip(*paired, strict=True)
    diff[list(ids)] = scores(b) - scores(a)
    per_team = np.nanmean(diff.reshape(count, -1), axis=1)
    rng = np.random.default_rng(115000)
    bootstrap = rng.choice(per_team, (5000, len(per_team))).mean(1)
    return {
        "raw": runs[0],
        "student": runs[1],
        "n": len(paired),
        "cutoff": len(runs[0]) - len(paired),
        "before": scores(a).mean(),
        "after": scores(b).mean(),
        "team_gain": per_team.tolist(),
        "interval": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
    }


def main():
    torch.set_num_threads(2)
    if (OUT / "fresh.json").exists():
        plan, panel = read(OUT / "design.json"), read(OUT / "fresh.json")
    else:
        plan, panel = design()
    if plan["inputs"] != hashes(FILES):
        raise ValueError("Inputs differ from the frozen design")
    dex = ninjask.Dex.load(str(FILES["format_json"]))
    pilot = load(FILES["player"])
    examples, keep, models = study(dex, pilot, plan)
    for student in models.values():
        assert [
            k
            for k, v in student.net.state_dict().items()
            if not torch.equal(v, pilot.net.state_dict()[k])
        ] == ["policy_head2.weight"]
    audit(pilot, examples, keep, models)
    former = list(plan["former"].values())
    for key, teams, start in [
        ("test", [r["team"] for r in plan["test"]], 120000),
        ("former", former, 130000),
    ]:
        result = evaluate(
            dex, pilot, teams, plan["panels"][1], start, {"branch": models["student"]}
        )
        freeze(OUT / (key + ".json"), result["branch"])
        print(key, result["branch"]["after"], flush=True)
    for key, teams, start in [
        ("fresh", panel["teams"], 140000),
        ("recheck", former, 150000),
    ]:
        result = evaluate(
            dex,
            pilot,
            teams,
            panel["opponents"],
            start,
            {"branch": models["student"], "retained": models["retained"]},
        )
        freeze(OUT / (key + "_scores.json"), result)
        print(key, [r["after"] for r in result.values()], flush=True)


if __name__ == "__main__":
    main()
