"""Measure free preview on one balanced seat per matchup of the pilot study."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from experiments.pilot_study.run import FILES, OUT, pairs
from pokezero import cycle_matches as cm
from pokezero import eval_search as ev
from pokezero.cycle_candidates import _sets
from pokezero.cycle_runner import freeze, hashes, read
from pokezero.search import search_preview_decisions_batch
from pokezero.teams import FormatHelper


def origins(row, helper):
    """Recover all three changed slots, including reused sets from other slots."""
    parent, team = (_sets(row[k]) for k in ("parent", "team"))
    slots = [j for j, m in enumerate(team) if m != parent[j]]
    if len(slots) != 3:
        raise ValueError("Expected three changed slots")
    (anchor,) = [
        j for j in slots if helper.base_species_key(team[j][0]) == row["species"]
    ]
    return {
        "anchor": anchor,
        "changed": slots,
        "new_sets": [j for j in slots if team[j] not in parent],
    }


def summarize(rows):
    out = {
        "games": len(rows),
        "different_trio": sum(set(r["raw"]) != set(r["search"]) for r in rows),
    }
    for key in ("candidates", "raw", "search"):
        options = [r[key] if key == "candidates" else [r[key]] for r in rows]
        counts = [
            max(len(set(t) & set(r["changed"])) for t in lines)
            for r, lines in zip(rows, options, strict=True)
        ]
        out[key] = {
            "anchor": sum(
                any(r["anchor"] in t for t in lines)
                for r, lines in zip(rows, options, strict=True)
            ),
            "max_changed_0_to_3": [counts.count(i) for i in range(4)],
        }
    return out


@torch.inference_mode()
def main():
    plan = read(OUT / "design.json")
    if plan["inputs"] != hashes(FILES):
        raise ValueError("Inputs differ from the frozen design")
    cases = pairs([r["team"] for r in plan["train"]], plan["panels"][0], 2, 108000)
    # Stop before turn one. No anchor is injected during ordinary league play.
    # The opponent need not search here. Our preview simulates its own worlds.
    ev._eval_worker_init(
        {
            "model_a_path": str(FILES["player"]),
            "model_b_path": None,
            "format_json": str(FILES["format_json"]),
            "embeddings_path": str(FILES["embeddings"]),
            "device_str": "cpu",
            "rayon_threads": 2,
            "search_cfg": cm.search_config(6),
            "train_teams": [],
            "use_set_catalog": False,
            "wave_games": 8,
            "turn_limit": 1,
            "play_temp": 0.0,
        }
    )
    torch.set_num_threads(3)
    ctx = ev._EVAL_WORKER_CTX
    helper = FormatHelper(read(FILES["format_json"]), dex=ctx["dex"])
    tags = [origins(r, helper) for r in plan["train"]]
    cards = [
        {"pair_id": j, "bucket": "selection", "t1": a, "t2": b, "seed": s}
        for j, (a, b, s) in enumerate(cases[::2])
    ]
    rows, trace = [], []

    def record(items, **kwargs):
        # One leg per pair: first opponent as p1, second as p2, for every team.
        # Unmeasured legs use Raw and do not enter the summary.
        chosen = [items[j + j // 2 % 2] for j in range(0, len(items), 2)]
        results = search_preview_decisions_batch(chosen, **kwargs)
        output = []
        for j, item in enumerate(items):
            seat = j % 2
            raw = int(item["prior_probs"].argmax())
            if seat != j // 2 % 2:
                output.append(
                    SimpleNamespace(
                        chosen_idx=raw, used_search=False, opp_preview_orders=None
                    )
                )
                continue
            res = results[j // 2]
            output.append(res)
            i = 2 * len(rows) + seat
            if (
                item["side"] != f"p{seat + 1}"
                or item["own_packed_team"] != cases[i][seat]
            ):
                raise RuntimeError("Unexpected search order")
            if (
                not res.used_search
                or res.worlds_built != 6
                or res.leaf_evals != 6 * 8 * 8
            ):
                raise RuntimeError("Incomplete preview Search")
            slots = item["action_meta"][:, 1:4]
            picks = np.flatnonzero(np.isfinite(res.action_q))
            if (
                len(picks) != 8
                or res.chosen_idx not in picks
                or res.anchor_added is not None
            ):
                raise RuntimeError("Expected eight freely chosen candidates")
            rows.append(
                {
                    "game": i,
                    "seed": cases[i][2],
                    **tags[i // 4],
                    "raw": slots[raw].tolist(),
                    "search": slots[res.chosen_idx].tolist(),
                    "candidates": slots[picks].tolist(),
                }
            )
        print(summarize(rows), flush=True)
        return output

    with patch.object(ev, "search_preview_decisions_batch", record):
        _, _, stats = ev._run_crossover_pairs(
            **ctx,
            pair_specs=cards,
            seed=cm.SEARCH_SEED,
            log_progress=False,
            paired_search_rng=True,
            keep_team_with_model=True,
            preview_trace=trace,
        )
    if stats["A"]["pv_searched"] != len(cards) or stats["A"]["bt_decs"]:
        raise RuntimeError("Expected only paired preview decisions")
    for r in rows:
        t = trace[r["game"]]
        if t["slots"] != r["search"] or 2 * t["pair_id"] + t["leg"] != r["game"]:
            raise RuntimeError("Trace mismatch")
    freeze(
        OUT / "preview_check.json",
        {
            "summary": summarize(rows),
            "search_seed": cm.SEARCH_SEED,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
