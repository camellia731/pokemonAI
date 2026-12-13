"""Frozen CPU Search comparison. Run with --baseline once, then with no flag."""

from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import sys
import time

for env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[env] = "2"
sys.dont_write_bytecode = True
here = Path(__file__).resolve().parent
root = here.parents[1]
baseline = "--baseline" in sys.argv
source = here / "before_internal_cleanup.zip" if baseline else root
snapshot = here / "search_parity_before.json"
sys.path.insert(0, str(source))

import ninjask
import numpy as np
import torch
import pokezero.search as search
from pokezero.catalog import build_catalog, load_format_json
from pokezero.cycle_matches import search_config
from pokezero.model import load_checkpoint, model_obs_version, encode_tracker_battle_obs
from pokezero.search import BeliefSampler, search_1ply_decision, search_1ply_decisions_batch, search_preview_decisions_batch


def encode(b, side, team, net, tables, dex):
    tr = ninjask.Tracker(dex, side)
    opp = ninjask.Tracker(dex, "p1" if side == "p2" else "p2")
    tr.feed(b.log(side, 0))
    tr.feed_battle(b)
    opp.feed(b.log("spectator", 0))
    req = json.loads(b.request(side))
    pv, fs = bool(req.get("teamPreview")), bool(req.get("forceSwitch"))
    legal = list(b.legal_choices(side))
    ids, mf, gf, am, ac = encode_tracker_battle_obs(tr, b, pv, fs, model_obs_version(net), include_calc=True)
    ids_t = torch.as_tensor(ids[None], dtype=torch.long)
    val, _, h, mt, active = net.encode_state(
        ids_t, torch.tensor(mf[None]), torch.tensor(gf[None]), tables, need_value=True, need_aux=False
    )
    logits = net.score_actions(
        ids=ids_t, mv_tab=tables[1], h_sp=h, mon_tokens=mt, own_active=active,
        action_meta=torch.tensor(am, dtype=torch.long), action_calc=torch.tensor(ac),
        group_idx=torch.zeros(len(am), dtype=torch.long), cand_len=torch.tensor([len(am)]),
    )
    prior = torch.softmax(logits, dim=0).numpy()
    assert len(legal) == len(prior) > 1
    return dict(tracker=tr, opp_public_tracker=opp, side=side, legal_choices=legal,
                valid_mask=np.ones(len(legal), bool), prior_probs=prior,
                prior_value=float(val[0]), action_meta=am, action_calc=ac,
                ids_row=ids, mon_tokens=mt, own_packed_team=team, is_force_switch=fs)


def states(dex, teams, model, tables):
    pv, turns, fs = [], [], []
    for i in range(2):
        pair = dict(p1=teams[i], p2=teams[i+4])
        b = ninjask.Battle(dex, *pair.values(), 602 + i)
        b.set_logging(True)
        def capture(side):
            return encode(b, side, pair[side], model, tables, dex)
        pv.extend(capture(side) for side in pair)
        b.choose("p1", "team 123")
        b.choose("p2", "team 456")
        turns.extend(capture(side) for side in pair)
        for _ in range(40):
            if b.ended:
                break
            pending = [side for side in pair if b.needs_choice(side)]
            for side in pending:
                if json.loads(b.request(side) or "{}").get("forceSwitch") and len(b.legal_choices(side)) >= 2:
                    fs.append(capture(side))
            if len(fs) > i:
                break
            for side in pending:
                b.choose_index(side, 0)
    assert fs and all(item["is_force_switch"] for item in fs)
    return pv, turns, fs


def serialize(result):
    data = asdict(result)
    data.pop("elapsed_ms")
    orders = data.pop("opp_preview_orders")
    data["opp_preview_orders"] = None if orders is None else {str(k): v for k, v in orders.items()}
    return data


def comparable(obj):
    if isinstance(obj, (np.ndarray, np.generic)):
        return obj.tolist()
    raise TypeError(type(obj))


@torch.inference_mode()
def run():
    assert Path(search.__file__).is_relative_to(source), search.__file__
    print("Search implementation", search.__file__, flush=True)
    torch.manual_seed(142)
    cycle = root / "artifacts/phase4/cycle02"
    fmt_path = root / "artifacts/gen9championsbssregmd.json"
    teams = (cycle / "psro/evolved_teams.txt").read_text(encoding="utf-8-sig").splitlines()
    fmt = load_format_json(fmt_path)
    dex = ninjask.Dex.load(str(fmt_path))
    net, _ = load_checkpoint(cycle / "player/gen_02/distilled.pt", map_location="cpu",
                             npz_path=root / "experiments/cycle03/inputs/target.npz")
    net.eval()
    tables = net.compute_entity_tables()
    pv, turns, fs = states(dex, teams, net, tables)
    common = dict(model=net, tables=tables, device=torch.device("cpu"), battle_cls=ninjask.Battle,
                  dex=dex, belief_sampler=BeliefSampler(build_catalog(fmt), fmt))
    base = replace(search_config(6), preview_rollout_turns=4, preview_max_opp=3)
    data = {}

    def probe(name, items, cfg, *, preview=False, temp=0.35, batch=False, shared=False, offset=0):
        local = [np.random.default_rng(890 + offset + j) for j in range(len(items))]
        global_rng = np.random.default_rng(77)
        args = dict(common, cfg=cfg, temperature=temp)
        if batch:
            inputs = [dict(it, rng=None if shared else r) for it, r in zip(items, local)]
            if preview:
                results = search_preview_decisions_batch(inputs, rng=global_rng, **args, batch_cls=ninjask.Batch)
            else:
                results = search_1ply_decisions_batch(inputs, rng=global_rng, **args)
        else:
            results = [search_1ply_decision(**it, is_preview=preview, rng=r, batch_cls=ninjask.Batch, **args)
                       for it, r in zip(items, local)]
        assert len(results) == len(items)
        for j, (res, rng) in enumerate(zip(results, local)):
            data[f"{name}.{j}"] = dict(serialize(res), rng=rng.bit_generator.state,
                                       global_rng=global_rng.bit_generator.state)
        print(f"{name:24}", [(r.chosen_idx, r.worlds_built, r.leaf_evals, r.used_ply2, r.used_ply3)
                               for r in results], flush=True)

    for kind, states_, is_pv in (("preview", pv, True), ("battle", turns, False), ("forced", fs, False)):
        probe(kind + ".single", states_, base, preview=is_pv)
        probe(kind + ".batch", states_, base, preview=is_pv, batch=True)
        probe(kind + ".shared", states_[:2], base, preview=is_pv, batch=True, shared=True, temp=0.)
        for j in range(len(states_)):
            probe(f"{kind}.one{j}", states_[j:j+1], base, preview=is_pv, batch=True, offset=j)
        for batch in (True, False):
            probe(f"{kind}.disabled{batch}", states_[:2], replace(base, ply=0), preview=is_pv, batch=batch)
    probe("preview.anchor", [dict(pv[0], preview_anchor=[3, 4, 5]), pv[1]], base,
          preview=True, batch=True)
    probe("preview.no_crn", pv[:2], replace(base, preview_crn=False), preview=True)
    for depth in (1, 2, 3):
        cfg = replace(base, ply=depth, worlds=2, settle_turns=3 if depth == 3 else 0, samples_per_pair=2,
                      ply2_q_margin=2.0, ply3_endgame_max_alive=6 if depth == 3 else 0)
        for batch in (True, False):
            probe(f"battle.depth{depth}.{batch}", turns[:2], cfg, batch=batch)
    probe("battle.mixed_mask", [turns[0], dict(turns[1], valid_mask=np.arange(len(turns[1]["prior_probs"])) == 0)],
          base, batch=True)
    return json.loads(json.dumps(data, default=comparable))


def compare(old, new):
    assert old.keys() == new.keys()
    issues = []
    for key in old:
        for k, val in old[key].items():
            actual = new[key][k]
            if k in ("action_q", "probs", "root_value"):
                if not np.array_equal(val, actual, equal_nan=True):
                    delta = np.abs(np.asarray(val)-np.asarray(actual))
                    issues.append((key, k, float(np.nanmax(delta))))
            elif val != actual:
                issues.append((key, k, "changed"))
    print(f"Compared {len(old)} decisions, {len(issues)} field differences", issues[:30])
    return issues


if __name__ == "__main__":
    t0 = time.perf_counter()
    data = run()
    print(f"Took {time.perf_counter()-t0:.2f}s", len(data), "decisions")
    if baseline:
        snapshot.write_text(json.dumps(data, sort_keys=True, indent=2), encoding="utf8")
    elif compare(json.loads(snapshot.read_text(encoding="utf8")), data):
        raise SystemExit(1)
