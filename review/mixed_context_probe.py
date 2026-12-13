"""Measure how strongly the allowed-pool summary affects species choices."""

import gzip
import json
from collections import Counter
from random import Random

import numpy as np
import torch

from experiments.cycle_live import selfplay_duels as duels
from experiments.cycle_live.selfplay_series import evidence
from pokezero.cycle_runner import files_at
from pokezero.direct_draft import load_drafter
from pokezero.duo_draft import _context, propose
from pokezero.mini_cup import INPUT
from pokezero.selfplay_cup import menus
from review.mixed_budget_probe import RUN, estimate


def training():
    rows = [
        row
        for file in sorted(RUN.glob("step-*/games.jsonl.gz"))
        for row in decode(file)
    ]
    if [row["step"] for row in rows] != list(range(128)):
        raise ValueError("Check mixed1 generation range")
    stats = {}
    for row in rows:
        mode = row["format"] + ("_search" if row["search"] else "_raw")
        s = stats.setdefault(mode, Counter())
        s.update(updates=1, cups=len(row["teams"]), games=len(row["games"]))
        s["learner_teams"] += len(row["teams"]) * 4
        s["same_outcome_pairs"] += sum(
            a == b for a, b in zip(row["games"][::2], row["games"][1::2], strict=True)
        )
    return stats


def decode(path):
    with gzip.open(path) as file:
        yield from map(json.loads, file)


def tournament():
    plan, _, rows = evidence(RUN / "duels-8", duels.summarize)
    # A G8 draw, its game seed and both seats recur in all three comparisons.
    pairs = [rows[f"8-{i}"] for i in (2, 4, 6)]
    if any([x["seed"] for x in arm] != [x["seed"] for x in pairs[0]] for arm in pairs):
        raise ValueError("Expected matched draws")
    scores = np.array([[r["scores"] for r in arm] for arm in pairs])
    lineups = np.array([[r["brought"][0] for r in arm] for arm in pairs])
    trios = np.sort(lineups, axis=-1)
    same = (trios == trios[0]).all(axis=(0, 3))
    return {
        "n": plan["n"],
        "points": float(scores.sum()),
        "games": scores.size,
        "paired_pct": estimate(scores.mean(axis=(0, 2))),
        "same_trio_vs_three_generations_by_seat": int(same.sum()),
        "foe_panels": len(pairs),
    }


@torch.no_grad()
def check_context():
    # Keep the same G8 prefixes across models, and the same legal mask in both arms.
    device = torch.device("cpu")
    index, last = load_drafter(files_at(INPUT), RUN / "step-0128/drafter.pt", "cpu")
    taxa = list(index.legal_species)
    worlds = menus(taxa, "limited", 512, Random("holdout-menu-84201"))
    args = last, index, [""] * len(worlds), worlds, 84202
    teams, records = propose(*args, size=6)
    for size in (2, 3):
        short, _ = propose(*args, size=size)
        if short != ["]".join(t.split("]")[:size]) for t in teams]:
            raise ValueError("The prefix depends on the requested team size")
    report = {"menus": len(worlds), "equal_prefixes": len(teams), "generations": {}}
    for gen, folder in [(0, INPUT), (4, RUN / "step-0064"), (8, RUN / "step-0128")]:
        idx, model = load_drafter(files_at(INPUT), folder / "drafter.pt", "cpu")
        if (
            list(idx.legal_species) != taxa
            or idx.legal_species_cat_idx != index.legal_species_cat_idx
        ):
            raise ValueError("Incompatible catalogs")
        tables = model.precompute_draft_tables(idx, device)
        meta, _ = _context(idx, worlds, tables.legal_sp)
        fixed = tables.legal_sp.mean(0).expand_as(meta)
        by_slot = []
        for pos in range(6):
            records_at_pos = [r.slots[pos] for r in records]
            allies = [s.prev_allies for s in records_at_pos]
            mega = [s.mega_count_before for s in records_at_pos]
            mask = torch.tensor(
                [s.avail_sp_mask for s in records_at_pos], dtype=torch.bool
            )

            distributions = []
            for context in (meta, fixed):
                logits = model.score_species_logits_batch(
                    allies, mega, idx, context, device, precomputed=tables
                )
                distributions.append(
                    torch.from_numpy(logits).masked_fill(~mask, -torch.inf).softmax(-1)
                )

            a, b = distributions
            tv = (a - b).abs().sum(dim=1) / 2
            by_slot.append(
                {
                    "top1_changed": int((a.argmax(1) != b.argmax(1)).sum()),
                    "mean_tv": float(tv.mean()),
                    "p95_tv": float(tv.quantile(0.95)),
                }
            )
        report["generations"][gen] = by_slot
    return report


if __name__ == "__main__":
    torch.set_num_threads(2)
    print(
        json.dumps(
            {
                "training": training(),
                "duels": tournament(),
                "context": check_context(),
            },
            indent=2,
        )
    )
