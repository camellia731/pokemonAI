"""One six-world decision per archived Raw branch. No model updates."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import torch

import ninjask
from pokezero import cycle_matches as cm
from pokezero import eval_search as ev
from pokezero.search import search_1ply_decisions_batch

from .run import (
    FILES,
    OUT,
    compare_actions,
    describe,
    first_change,
    freeze,
    hashes,
    load,
    logits,
    pairs,
    play,
    read,
)


def replay(dex, pilot, plan, archived):
    def games(key):
        return pairs([r[key] for r in plan["train"]], plan["panels"][0], 2, 108000)

    cards = games("team")
    a, refs = play(dex, games("parent"), pilot, capture=True)
    b, traces = play(dex, cards, pilot, capture=True)
    assert (a, b) == (archived["parent"], archived["child"])
    targets = {}
    for i, (ref, trace) in enumerate(zip(refs, traces, strict=True)):
        node = first_change(ref, trace)
        if node is not None:
            pos = next(j for j, x in enumerate(trace) if x is node)
            targets[i] = (pos, node)
    assert list(targets) == [r["game"] for r in archived["rows"]]
    return cards, targets


def search(dex, pilot, cards, targets):
    """Replay both sides greedily. Ask Search on the side, never steer the replay."""
    fmt = ev.load_format_json(str(FILES["format_json"]))
    catalog = ev.build_catalog(fmt)
    cfg = replace(cm.search_config(6), preview_search=False)
    specs = [
        {"pair_id": i, "bucket": "probe", "t1": t, "t2": u, "seed": s}
        for i, (t, u, s) in enumerate(cards[::2])
    ]

    # Paired evaluation assigns each seat an independent stream. The replay
    # never consumes it. Use its initial state only to identify the game.
    def key(rng):
        return rng.bit_generator.state["state"]["state"]

    ids = {
        key(np.random.default_rng([cm.SEARCH_SEED, s, i % 2])): i
        for i, (_, _, s) in enumerate(cards)
    }
    found = {}
    seen = [0] * len(cards)

    def probe(items, **kwargs):
        batch = {}
        for item in items:
            i = ids[key(item["rng"])]
            step = seen[i]
            seen[i] += 1
            if i not in targets or step != targets[i][0]:
                continue
            node = targets[i][1]
            assert item["side"] == f"p{node.seat + 1}"
            assert item["tracker"].view() == node.trackers[node.seat].view(), i
            assert item["legal_choices"] == node.choices()
            assert item["prior_probs"].argmax() == node.choice
            assert item["belief_filter"].initialized
            # Only the public mirror of the opponent is available to Search.
            stream = np.random.default_rng([cm.SEARCH_SEED, cards[i][2], node.seat])
            batch[i] = dict(item, rng=stream, exclude_team_key=None)
        if batch:
            results = search_1ply_decisions_batch(list(batch.values()), **kwargs)
            found.update(zip(batch, results, strict=True))
            print("searched", len(found), flush=True)
        return [None] * len(items)

    with patch.object(ev, "search_1ply_decisions_batch", probe):
        ev._run_crossover_pairs(
            pair_specs=specs,
            model_a=pilot.net,
            model_b=pilot.net,
            tables_a=pilot.tables,
            tables_b=pilot.tables,
            obs_v_a=pilot.v,
            obs_v_b=pilot.v,
            cfg_a=cfg,
            cfg_b=replace(cfg, ply=0),
            catalog=catalog,
            belief_sampler=ev.BeliefSampler(catalog, fmt, set_catalog=None),
            fmt_belief_idx=ev.FormatBeliefIndex(fmt, catalog),
            dex=dex,
            device=torch.device("cpu"),
            wave_games=cm.WAVE_GAMES,
            turn_limit=1 + max(n.battle.turn for _, n in targets.values()),
            play_temp=0,
            seed=cm.SEARCH_SEED,
            paired_search_rng=True,
            keep_team_with_model=True,
            log_progress=False,
        )
    assert found.keys() == targets.keys()
    return found


def diagnostics(pilot, targets, rows):
    grads = [[], []]
    mass = [0.0, 0.0]
    for (_, n), r in zip(targets.values(), rows, strict=True):
        assert describe(n) == (r["actor"], r["choices"]) and n.choice == r["chosen"]
        z = torch.from_numpy(logits(pilot, n))
        mask = torch.tensor(r["bad"])
        p = z.softmax(0)
        q = z.masked_fill(mask, -torch.inf).softmax(0)
        group = int(mask[n.choice])
        grads[group].append((p - q).numpy() @ n.features)
        mass[group] += float(p[mask].sum())
    a, b = [np.sum(g, axis=0) for g in grads]
    return {
        "other_mass_share": round(mass[0] / sum(mass), 5),
        "gradient_cosine": round(
            float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))), 5
        ),
    }


@torch.inference_mode()
def main():
    plan = read(OUT / "design.json")
    assert hashes(FILES) == plan["inputs"]
    dex = ninjask.Dex.load(str(FILES["format_json"]))
    pilot = load(FILES["player"])
    archive = read(OUT / "branches.json")
    cards, targets = replay(dex, pilot, plan, archive)
    predictions = search(dex, pilot, cards, targets)
    stats = diagnostics(pilot, targets, archive["rows"])
    print(stats, flush=True)
    audit = read(OUT / "audit.json")["rows"]
    cases = list(targets.items())
    assert len(audit) == len(cases)
    rows = []
    for start in range(0, len(cases), 16):
        batch = cases[start : start + 16]
        check = audit[start : start + 16]
        scores = compare_actions(
            pilot, [n for _, (_, n) in batch], [x["seeds"] for x in check]
        )
        for (i, (_, n)), prev, q in zip(batch, check, scores, strict=True):
            pred = predictions[i]
            assert np.isfinite(q).all()
            chosen = {k: prev["picks"][k] for k in ("raw", "filtered")}
            assert chosen["raw"] == n.choice
            assert all(q[:, j].sum() == prev["points"][k] for k, j in chosen.items())
            chosen["search"] = int(pred.chosen_idx)
            rows.append(
                {
                    "game": i,
                    "flagged": prev["flagged"],
                    "picks": chosen,
                    "worlds": int(pred.worlds_built),
                    "used": bool(pred.used_search),
                    "candidates": np.flatnonzero(np.isfinite(pred.action_q)).tolist(),
                    "points": {k: float(q[:, j].sum()) for k, j in chosen.items()},
                }
            )
        print("audited", len(rows), flush=True)
    for flag in (True, False):
        part = [r for r in rows if r["flagged"] == flag]
        print(len(part), {k: sum(r["points"][k] for r in part) for k in chosen})
    freeze(OUT / "search_check.json", {"training": stats, "rows": rows})


if __name__ == "__main__":
    main()
