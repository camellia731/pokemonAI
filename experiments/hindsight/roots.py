"""Probe fixed pre-choice observations. Search never steers the archived trajectory."""

import json
from dataclasses import replace
from hashlib import sha256

import numpy as np
import torch

import ninjask
from experiments.condition_search.discover import Lab, player, read
from pokezero import eval_search as ev
from pokezero.cycle_matches import search_config
from pokezero.model import encode_tracker_battle_obs
from pokezero.replay import decide_single

from .ablate import ROOT
from .challenge import variants as ability_variants
from .mine import update
from .replay import replay


def probe(lab, pilot, index, sampler, game, targets):
    side = f"p{1 + game['seat']}"
    cfg = replace(search_config(6), preview_search=False)
    # Take only the prefix, ignoring the archived opponent reply at each root.
    path = [replay(lab.dex, game, target=i) for i in range(max(targets) + 1)]
    rows = {}
    for seed in range(123, 131):
        tracker = ninjask.Tracker(lab.dex, side)
        public = ninjask.Tracker(lab.dex, f"p{2 - game['seat']}")
        belief = ev.OpponentBeliefFilter(
            side=side, dex=lab.dex, format_index=index, own_packed_team=game["team"]
        )
        seen = 0
        for i, n in enumerate(path):
            if not n or not n.b.needs_choice(side):
                if not n or i in targets:
                    raise ValueError(f"Original history unavailable at step {i}")
                continue
            b = n.b
            public.feed(b.log("spectator", seen))
            extra = {}
            pick, seen, *_ = decide_single(
                b,
                side,
                tracker,
                seen,
                pilot.net,
                pilot.tables,
                torch.device("cpu"),
                0.0,
                None,
                np.random.default_rng(seed),
                opp_public_tracker=public,
                search_cfg=cfg if i == 0 or i in targets else None,
                belief_sampler=sampler,
                belief_filter=belief,
                extras_out=extra,
                own_packed_team=game["team"],
                battle_cls=ninjask.Battle,
                dex=lab.dex,
                batch_cls=ninjask.Batch,
            )
            if i not in targets:
                continue
            search = extra["search_res"]
            if (
                not search.used_search
                or search.worlds_built != cfg.worlds
                or tracker.view() != n.obs[0].view()
            ):
                raise RuntimeError("Incomplete search or divergent tracker")
            labels = [entry[3] for entry in n.labels]
            if i not in rows:
                tensors = encode_tracker_battle_obs(tracker, b, False, n.labels[0][2], pilot.v)
                history = [b.log(side, 0), b.request(side), labels]
                raw = extra["raw_probs"]
                rows[i] = {
                    "turn": b.turn,
                    "step": i,
                    "actor": n.labels[0][1],
                    "actions": labels,
                    "input_sha256": sha256(b"".join(x.tobytes() for x in tensors)).hexdigest(),
                    "history_sha256": sha256(json.dumps(history).encode()).hexdigest(),
                    "raw": {"pick": labels[int(raw.argmax())], "probs": raw.tolist()},
                    "search": [],
                }
            rows[i]["search"].append(
                {
                    "seed": seed,
                    "pick": labels[pick],
                    "worlds": int(search.worlds_built),
                    "probs": search.probs.tolist(),
                }
            )
    return list(rows.values())


def variants(lab, game, case, cases):
    for ability, changed in ability_variants(lab, game, case):
        yield "original" if changed["foe"] == game["foe"] else "foe_" + ability, changed
    for alt in cases:
        if alt["group"] == "transfer" and alt["game"] == case["game"]:
            for e in alt["high"]["edits"]:
                if e["kind"] == "move":
                    yield "own_" + e["to"], {**game, "team": update(game["team"], e)}


def compare(rows):
    """Compare matches seed-for-seed, before and after the hidden state may be revealed."""
    base = {r["game"]: r["roots"] for r in rows if r["variant"] == "original"}
    for row in rows:
        for root, ref in zip(row["roots"], base[row["game"]], strict=True):
            root["same_as_original"] = {
                k: root[k] == ref[k] for k in ("input_sha256", "history_sha256", "raw", "search")
            }
    return rows


def main():
    lab, pilot = Lab(), player()
    catalog = ev.build_catalog(lab.fmt)
    index = ev.FormatBeliefIndex(lab.fmt, catalog)
    sampler = ev.BeliefSampler(catalog, lab.fmt, set_catalog=None)
    games = read(ROOT / "games.json")
    cases = [r["case"] for r in read(ROOT / "confirm.json")]
    output = []
    for c in cases:
        prep = next((e["at"] for e in c["high"]["edits"] if e["kind"] == "action"), None)
        if c["group"] != "primary" or prep is None:
            continue
        g = games[c["game"]]
        follow = next(i for i, (a, _) in enumerate(g["steps"]) if i > prep and a and not a[2])
        for name, game in variants(lab, g, c, cases):
            roots = probe(lab, pilot, index, sampler, game, (prep, follow))
            output.append({"game": c["game"], "variant": name, "roots": roots})
            print(name, [[s["pick"] for s in r["search"]] for r in roots], flush=True)
    (ROOT / "roots.json").write_text(json.dumps(compare(output), allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
