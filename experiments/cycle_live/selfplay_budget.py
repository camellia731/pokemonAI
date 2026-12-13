"""Evaluate one vs four proposals on fresh full-pool cups against the original Drafter."""

import argparse
import gzip
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from pokezero.cycle_runner import files_at, freeze, hashes, read
from pokezero.direct_draft import load_drafter
from pokezero.duo_cup import evaluate, summary
from pokezero.mini_cup import INPUT, _init
from pokezero.selfplay_cup import draft
from pokezero.teams import parse_packed_team


def compare(mixed, raw, subdir="budget"):
    """Pair two completed budget evaluations, keeping both seats and all trials together."""
    a, b = mixed / subdir, raw / subdir
    opponents = read(a / "opponents.json")
    old = read(a / "before.json")
    if opponents != read(b / "opponents.json") or old != read(b / "before.json"):
        raise ValueError("Opponents or original proposals differ")
    seen = set()
    for base in (mixed, raw):
        for log in base.glob("step-*/games.jsonl.gz"):
            with gzip.open(log) as stream:
                for line in stream:
                    seen.update(t for cup in json.loads(line)["teams"] for t in cup)
    if not seen:
        raise ValueError("Missing training games")

    def variety(rows):
        teams = [
            tuple(sorted(m.species for m in parse_packed_team(team)))
            for (row,) in rows
            for team in row["partners"]
        ]
        forms = Counter(form for team in teams for form in team)
        return {
            "teams": len(teams),
            "distinct_sixes": len(set(teams)),
            "forms": len(forms),
            "most_common": dict(forms.most_common(8)),
        }

    control, challenger = read(b / "after.json"), read(a / "after.json")
    data = {
        "before": "control",
        "after": "mixed",
        "summary": summary(control, challenger),
        "training_overlap": len(seen.intersection(opponents)),
        "variety": {
            "old": variety(old),
            "control": variety(control),
            "mixed": variety(challenger),
        },
    }
    freeze(a / "comparison.json", data)
    return data


def run(challenger, out, seed, cups, workers):
    torch.set_num_threads(2)
    files = files_at(INPUT)
    models = {"before": INPUT / "drafter.pt", "after": challenger / "drafter.pt"}
    freeze(
        out / "manifest.json",
        {"seed": seed, "cups": cups, "hashes": hashes(files | models)},
    )
    index, base = load_drafter(files, models["before"], "cpu")
    dex = index.helper.dex
    pool = list(index.legal_species)
    # Independent from both generators. Each menu has two practice then two held-out opponents.
    foes, _ = draft(base, index, dex, [pool] * (4 * cups), 6, seed)
    plan = [
        {
            "size": 6,
            "menu": pool,
            "anchors": [""],
            "seed": 2**31 + 4 * i,
            "foes": foes[4 * i : 4 * i + 4],
        }
        for i in range(cups)
    ]
    if len(set(foes)) != len(foes):
        raise ValueError("Identical practice and evaluation opponents")
    freeze(out / "opponents.json", foes)
    reports, counts = {}, {}
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(files,)) as exe:
        for label, path in models.items():
            _, model = load_drafter(files, path, "cpu")
            reports[label], counts[label] = evaluate(
                model, index, plan, exe, dex, seed + 1
            )
            freeze(out / (label + ".json"), reports[label])
            print(label, counts[label], "games", flush=True)
    result = summary(**reports) | {"games": counts}
    freeze(out / "summary.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("challenger", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--seed", type=int, default=28384)
    cli.add_argument("--cups", type=int, default=256)
    cli.add_argument("--workers", type=int, default=4)
    print(run(**vars(cli.parse_args())))
