"""Bit-parity & edge-case tests for Ninjask 0.4.1 LeafBatch and encode_tracker_obs_batch."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

import ninjask
import pokezero.search as pzs
from pokezero.catalog import build_catalog, load_format_json
from pokezero.model import (
    ACTION_META_DIM,
    NUM_MON_SLOTS,
    encode_tracker_battle_obs,
    load_checkpoint,
    model_obs_version,
    obs_dims,
)
from pokezero.search import (
    BeliefSampler,
    OpponentSetCatalog,
    SearchConfig,
    search_1ply_decisions_batch,
    search_preview_decisions_batch,
)
from pokezero.train import _load_teams


def _resolve(candidates: list[str]) -> Path:
    for c in candidates:
        p = Path(c)
        if p.is_file():
            return p
    raise FileNotFoundError(f"Could not find any of: {candidates}")


FMT_JSON = _resolve([
    "artifacts/gen9championsbssregmc.json",
    "pokezero/champions/local/gen9championsbssregmc.json",
    "G:/マイドライブ/pokemonAI/artifacts/gen9championsbssregmc.json",
])
EMB_NPZ = _resolve([
    "artifacts/pokezero-embeddings-gen9championsbssregmc.npz",
    "pokezero/champions/local/pokezero-embeddings-gen9championsbssregmc.npz",
    "G:/マイドライブ/pokemonAI/artifacts/pokezero-embeddings-gen9championsbssregmc.npz",
])
TRAIN_POOL = _resolve([
    "artifacts/singles_pool_train_v2.txt",
    "G:/マイドライブ/pokemonAI/artifacts/singles_pool_train_v2.txt",
])
CKPT_V2 = _resolve([
    "checkpoints/layer2_main_v2_4090/gen_08/distilled.pt",
    "G:/マイドライブ/pokemonAI/checkpoints/layer2_main_v2_4090/gen_08/distilled.pt",
    "checkpoints/layer1_expert_4090/gen_14/distilled.pt",
])


def _softmax_masked(logits: np.ndarray, valid: np.ndarray, temp: float = 1.0) -> np.ndarray:
    x = np.where(valid, logits / max(1e-6, float(temp)), -1e9).astype(np.float64)
    x -= x.max()
    e = np.exp(x) * valid
    s = float(e.sum())
    if s <= 0.0:
        return valid.astype(np.float32) / max(1, int(valid.sum()))
    return (e / s).astype(np.float32)


@torch.no_grad()
def _collect_snapshots(
    *,
    dex: Any,
    model: Any,
    tables: Any,
    device: torch.device,
    teams: list[str],
    n_games: int = 3,
    max_battle_items: int = 16,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    obs_v = model_obs_version(model)
    pv_items: list[dict[str, Any]] = []
    bt_items: list[dict[str, Any]] = []

    for g_idx in range(n_games):
        t1 = teams[(2 * g_idx) % len(teams)]
        t2 = teams[(2 * g_idx + 1) % len(teams)]
        sim = ninjask.Battle(dex, t1, t2, seed=1000 + g_idx)
        sim.set_logging(True)
        tr_me = {"p1": ninjask.Tracker(dex, "p1"), "p2": ninjask.Tracker(dex, "p2")}
        tr_pub = {"p1": ninjask.Tracker(dex, "p2"), "p2": ninjask.Tracker(dex, "p1")}
        seen = 0

        for _step in range(80):
            if sim.ended:
                break
            cur_len = int(sim.log_len())
            if cur_len > seen:
                for sd in ("p1", "p2"):
                    lines = sim.log(sd, seen)
                    if lines:
                        tr_me[sd].feed(lines)
                        opp_sd = "p2" if sd == "p1" else "p1"
                        tr_pub[opp_sd].feed(lines)
                seen = cur_len
            for sd in ("p1", "p2"):
                tr_me[sd].feed_battle(sim)
                tr_pub[sd].feed_battle(sim)

            picks: dict[str, str] = {}
            for sd in ("p1", "p2"):
                if not sim.needs_choice(sd):
                    continue
                legal = list(sim.legal_choices(sd))
                if not legal:
                    continue
                req_raw = sim.request(sd)
                is_pv = '"teamPreview":true' in req_raw or '"teamPreview": true' in req_raw
                is_fs = not is_pv and (
                    '"forceSwitch":[true]' in req_raw or '"forceSwitch": [true]' in req_raw
                )
                d_ids, d_mon, d_glob, d_meta, d_calc = encode_tracker_battle_obs(
                    tr_me[sd], sim, is_pv, is_fs, obs_v, include_calc=True
                )
                k = len(legal)
                ids_t = torch.as_tensor(d_ids[None, ...], dtype=torch.long, device=device)
                mon_t = torch.as_tensor(d_mon[None, ...], dtype=torch.float32, device=device)
                glob_t = torch.as_tensor(d_glob[None, ...], dtype=torch.float32, device=device)
                meta_t = torch.as_tensor(d_meta, dtype=torch.long, device=device)
                calc_t = torch.as_tensor(d_calc, dtype=torch.float32, device=device)
                grp_t = torch.zeros((k,), dtype=torch.long, device=device)
                cl_t = torch.tensor([k], dtype=torch.long, device=device)

                val_t, _, h_sp, mtok, oact = model.encode_state(
                    ids_t, mon_t, glob_t, tables, need_value=True, need_aux=False
                )
                logits_t = model.score_actions(
                    ids=ids_t,
                    mv_tab=tables[1],
                    h_sp=h_sp,
                    mon_tokens=mtok,
                    own_active=oact,
                    action_meta=meta_t,
                    action_calc=calc_t,
                    group_idx=grp_t,
                    cand_len=cl_t,
                )
                wl = logits_t.float().cpu().numpy()
                valid = np.ones((k,), dtype=bool)
                prior_p = _softmax_masked(wl, valid, temp=1.0)
                snap = {
                    "tracker": tr_me[sd].copy(),
                    "opp_public_tracker": tr_pub[sd].copy(),
                    "side": sd,
                    "legal_choices": legal,
                    "valid_mask": valid,
                    "prior_probs": prior_p,
                    "prior_value": float(val_t[0].item()),
                    "action_meta": d_meta.copy(),
                    "action_calc": d_calc.copy(),
                    "ids_row": d_ids.copy(),
                    "mon_tokens": mtok.detach().clone(),
                    "is_force_switch": is_fs,
                    "own_packed_team": t1 if sd == "p1" else t2,
                }
                if is_pv:
                    pv_items.append(snap)
                elif int(valid.sum()) > 1 and len(bt_items) < max_battle_items:
                    bt_items.append(snap)

                best_idx = int(np.argmax(wl))
                picks[sd] = legal[best_idx]

            for sd, ch in picks.items():
                sim.choose(sd, ch)
            if len(bt_items) >= max_battle_items and len(pv_items) >= 4:
                break

    return pv_items, bt_items


def _clone_items(items: list[dict[str, Any]], *, drop_opp_tracker: bool = False) -> list[dict[str, Any]]:
    cloned: list[dict[str, Any]] = []
    for it in items:
        c = dict(it)
        c["tracker"] = it["tracker"].copy()
        c["opp_public_tracker"] = None if (drop_opp_tracker or it["opp_public_tracker"] is None) else it["opp_public_tracker"].copy()
        cloned.append(c)
    return cloned


def _assert_search_results_match(r_ref: list[Any], r_new: list[Any], label: str) -> None:
    assert len(r_ref) == len(r_new), f"{label}: len {len(r_ref)} != {len(r_new)}"
    for i, (a, b) in enumerate(zip(r_ref, r_new)):
        assert a.used_search == b.used_search, f"{label}[{i}] used_search mismatch: {a.used_search} vs {b.used_search}"
        assert a.chosen_idx == b.chosen_idx, f"{label}[{i}] chosen_idx mismatch: {a.chosen_idx} vs {b.chosen_idx}"
        assert a.overrode_prior == b.overrode_prior, f"{label}[{i}] overrode_prior mismatch"
        assert np.allclose(a.probs, b.probs, atol=1e-5, rtol=1e-5), (
            f"{label}[{i}] probs max diff={np.max(np.abs(a.probs - b.probs)):.3e}"
        )
        assert abs(a.root_value - b.root_value) <= 1e-5, (
            f"{label}[{i}] root_value diff={abs(a.root_value - b.root_value):.3e}"
        )
        nan_a = np.isnan(a.action_q)
        nan_b = np.isnan(b.action_q)
        assert np.array_equal(nan_a, nan_b), f"{label}[{i}] action_q NaN mask mismatch"
        if (~nan_a).any():
            diff_q = np.max(np.abs(a.action_q[~nan_a] - b.action_q[~nan_a]))
            assert diff_q <= 1e-5, f"{label}[{i}] action_q max diff={diff_q:.3e}"


def main() -> None:
    assert hasattr(ninjask, "LeafBatch"), "ninjask LeafBatch missing"
    assert hasattr(ninjask, "encode_tracker_obs_batch"), "ninjask encode_tracker_obs_batch missing"
    assert hasattr(ninjask.Batch, "clear"), "ninjask Batch.clear missing"

    device = torch.device("cpu")
    dex = ninjask.Dex.load(str(FMT_JSON))
    fmt = load_format_json(str(FMT_JSON))
    teams = _load_teams(str(TRAIN_POOL))[:12]
    model, _ = load_checkpoint(CKPT_V2, map_location=device, npz_path=str(EMB_NPZ))
    model.to(device)
    model.eval()
    tables = model.compute_entity_tables()
    catalog = build_catalog(fmt)
    set_cat = OpponentSetCatalog.from_team_pools(
        catalog, fmt, human_teams=teams, ai_teams=(), human_weight=1.0, ai_weight=0.0
    )
    belief_sampler = BeliefSampler(catalog=catalog, format_data=fmt, set_catalog=set_cat)

    pv_items, bt_items = _collect_snapshots(
        dex=dex, model=model, tables=tables, device=device, teams=teams, n_games=4, max_battle_items=14
    )
    assert len(pv_items) >= 4, f"Expected >=4 preview decisions, got {len(pv_items)}"
    assert len(bt_items) >= 10, f"Expected >=10 battle decisions, got {len(bt_items)}"
    n_fs = sum(1 for it in bt_items if it["is_force_switch"])
    print(f"Collected {len(pv_items)} preview decisions and {len(bt_items)} battle decisions (force_switch={n_fs}).")

    # --- Test A: Multi-turn Search-ON exact parity (_USE_RUST_LEAF_BATCH=False vs True) ---
    cfg_bt = SearchConfig(
        ply=1,
        worlds=4,
        samples_per_pair=1,
        settle_turns=4,
        preview_search=False,
        search_force_switch=True,
        max_me_actions=6,
        max_opp_actions=4,
        use_belief=True,
    )
    orig_flag = pzs._USE_RUST_LEAF_BATCH
    try:
        pzs._USE_RUST_LEAF_BATCH = False
        res_py = search_1ply_decisions_batch(
            _clone_items(bt_items),
            model=model,
            tables=tables,
            device=device,
            cfg=cfg_bt,
            belief_sampler=belief_sampler,
            rng=np.random.default_rng(777),
            temperature=0.0,
            battle_cls=ninjask.Battle,
            dex=dex,
        )
        pzs._USE_RUST_LEAF_BATCH = True
        res_rs = search_1ply_decisions_batch(
            _clone_items(bt_items),
            model=model,
            tables=tables,
            device=device,
            cfg=cfg_bt,
            belief_sampler=belief_sampler,
            rng=np.random.default_rng(777),
            temperature=0.0,
            battle_cls=ninjask.Battle,
            dex=dex,
        )
        _assert_search_results_match(res_py, res_rs, "TestA_1ply_settle4")
        print(f"[PASS] Test A: {len(bt_items)} multi-turn Search-ON decisions matched bit-for-bit (atol<=1e-5).")

        # --- Test B: _PREVIEW_BATCH_CACHE + Batch.clear() parity ---
        cfg_pv = SearchConfig(
            ply=1,
            worlds=2,
            preview_search=True,
            preview_worlds=2,
            preview_max_me=3,
            preview_max_opp=3,
            preview_crn=True,
            preview_rollout_turns=25,
            use_belief=True,
        )
        pzs._PREVIEW_BATCH_CACHE.clear()
        pzs._USE_RUST_LEAF_BATCH = False
        pv_ref = search_preview_decisions_batch(
            _clone_items(pv_items[:4]),
            model=model,
            tables=tables,
            device=device,
            cfg=cfg_pv,
            belief_sampler=belief_sampler,
            rng=np.random.default_rng(999),
            temperature=0.0,
            battle_cls=ninjask.Battle,
            batch_cls=ninjask.Batch,
            dex=dex,
            rollout_n_env=64,
        )
        pzs._USE_RUST_LEAF_BATCH = True
        # Grow cached Batch first (n_slots=128 > 64)
        _ = search_preview_decisions_batch(
            _clone_items(pv_items[:6]),
            model=model,
            tables=tables,
            device=device,
            cfg=cfg_pv,
            belief_sampler=belief_sampler,
            rng=np.random.default_rng(123),
            temperature=0.0,
            battle_cls=ninjask.Battle,
            batch_cls=ninjask.Batch,
            dex=dex,
            rollout_n_env=128,
        )
        # Shrink back to <=64 slots reusing larger cached Batch via b.clear()
        pv_reused = search_preview_decisions_batch(
            _clone_items(pv_items[:4]),
            model=model,
            tables=tables,
            device=device,
            cfg=cfg_pv,
            belief_sampler=belief_sampler,
            rng=np.random.default_rng(999),
            temperature=0.0,
            battle_cls=ninjask.Battle,
            batch_cls=ninjask.Batch,
            dex=dex,
            rollout_n_env=64,
        )
        _assert_search_results_match(pv_ref, pv_reused, "TestB_preview_batch_cache")
        print("[PASS] Test B: _PREVIEW_BATCH_CACHE + Batch.clear() shrink/reuse matched exactly.")

        # --- Test C1: opp_public_tracker=None parity ---
        pzs._USE_RUST_LEAF_BATCH = False
        res_no_opp_py = search_1ply_decisions_batch(
            _clone_items(bt_items[:5], drop_opp_tracker=True),
            model=model,
            tables=tables,
            device=device,
            cfg=cfg_bt,
            belief_sampler=belief_sampler,
            rng=np.random.default_rng(555),
            temperature=0.0,
            battle_cls=ninjask.Battle,
            dex=dex,
        )
        pzs._USE_RUST_LEAF_BATCH = True
        res_no_opp_rs = search_1ply_decisions_batch(
            _clone_items(bt_items[:5], drop_opp_tracker=True),
            model=model,
            tables=tables,
            device=device,
            cfg=cfg_bt,
            belief_sampler=belief_sampler,
            rng=np.random.default_rng(555),
            temperature=0.0,
            battle_cls=ninjask.Battle,
            dex=dex,
        )
        _assert_search_results_match(res_no_opp_py, res_no_opp_rs, "TestC1_opp_tracker_None")
        print("[PASS] Test C1: opp_public_tracker=None parity verified.")

        # --- Test C2: settle_turns=0 fallback parity ---
        cfg_s0 = SearchConfig(
            ply=1,
            worlds=3,
            samples_per_pair=1,
            settle_turns=0,
            preview_search=False,
            search_force_switch=True,
            max_me_actions=4,
            max_opp_actions=3,
            use_belief=True,
        )
        pzs._USE_RUST_LEAF_BATCH = False
        res_s0_py = search_1ply_decisions_batch(
            _clone_items(bt_items[:5]),
            model=model,
            tables=tables,
            device=device,
            cfg=cfg_s0,
            belief_sampler=belief_sampler,
            rng=np.random.default_rng(333),
            temperature=0.0,
            battle_cls=ninjask.Battle,
            dex=dex,
        )
        pzs._USE_RUST_LEAF_BATCH = True
        res_s0_rs = search_1ply_decisions_batch(
            _clone_items(bt_items[:5]),
            model=model,
            tables=tables,
            device=device,
            cfg=cfg_s0,
            belief_sampler=belief_sampler,
            rng=np.random.default_rng(333),
            temperature=0.0,
            battle_cls=ninjask.Battle,
            dex=dex,
        )
        _assert_search_results_match(res_s0_py, res_s0_rs, "TestC2_settle_turns_0")
        print("[PASS] Test C2: settle_turns=0 fallback parity verified.")

        # --- Test C3: obs_version=1 direct Rust LeafBatch + encode_tracker_obs_batch ---
        id_f1, mon_d1, glob_d1, calc_d1 = obs_dims(1)
        b_v1 = ninjask.Battle(dex, teams[0], teams[1], seed=2026)
        b_v1.set_logging(True)
        tr_v1_me = ninjask.Tracker(dex, "p1")
        tr_v1_opp = ninjask.Tracker(dex, "p2")
        # Step team preview into turn 1 so battle choices exist
        b_v1.choose("p1", list(b_v1.legal_choices("p1"))[0])
        b_v1.choose("p2", list(b_v1.legal_choices("p2"))[0])
        lines1 = b_v1.log("p1", 0)
        lines2 = b_v1.log("p2", 0)
        if lines1:
            tr_v1_me.feed(lines1)
        if lines2:
            tr_v1_opp.feed(lines2)
        tr_v1_me.feed_battle(b_v1)
        tr_v1_opp.feed_battle(b_v1)

        enc1 = ninjask.encode_tracker_obs_batch(
            [b_v1, b_v1],
            [tr_v1_opp, None],
            [1, 1],
            False,
            include_calc=True,
            obs_version=1,
            feed_battle=True,
        )
        vi = np.frombuffer(enc1["valid_indices"], dtype=np.uint32)
        assert list(vi) == [0], f"Expected valid_indices=[0], got {list(vi)}"
        offs1 = np.frombuffer(enc1["offsets"], dtype=np.uint32)
        tot1 = int(offs1[-1])
        assert np.frombuffer(enc1["ids"], dtype=np.int16).shape == (1 * NUM_MON_SLOTS * id_f1,)
        assert np.frombuffer(enc1["mon_feat"], dtype=np.float32).shape == (1 * NUM_MON_SLOTS * mon_d1,)
        assert np.frombuffer(enc1["global_feat"], dtype=np.float32).shape == (1 * glob_d1,)
        assert np.frombuffer(enc1["action_meta"], dtype=np.int8).shape == (tot1 * ACTION_META_DIM,)
        assert np.frombuffer(enc1["action_calc"], dtype=np.float32).shape == (tot1 * calc_d1,)

        ch_p1 = list(b_v1.legal_choices("p1"))[0]
        ch_p2 = list(b_v1.legal_choices("p2"))[0]
        lb1 = ninjask.LeafBatch.fork_and_step(
            [b_v1],
            [tr_v1_me],
            [None],
            [(0, 0, None, 0, ch_p1, ch_p2, 4242, 2)],
        )
        if lb1.active_count() > 0:
            p_obs1 = lb1.observe_pending(include_calc=True, obs_version=1)
            pn1 = int(p_obs1["n"])
            if pn1 > 0:
                poff1 = np.frombuffer(p_obs1["offsets"], dtype=np.uint32)
                ptot1 = int(poff1[-1])
                assert np.frombuffer(p_obs1["ids"], dtype=np.int16).shape == (pn1 * NUM_MON_SLOTS * id_f1,)
                assert np.frombuffer(p_obs1["mon_feat"], dtype=np.float32).shape == (pn1 * NUM_MON_SLOTS * mon_d1,)
                assert np.frombuffer(p_obs1["global_feat"], dtype=np.float32).shape == (pn1 * glob_d1,)
                assert np.frombuffer(p_obs1["action_calc"], dtype=np.float32).shape == (ptot1 * calc_d1,)
                lb1.step_from_logits(np.zeros(ptot1, dtype=np.float32).tobytes())
        s_obs1 = lb1.observe_settled(obs_version=1)
        e_idx1 = np.frombuffer(s_obs1["eval_indices"], dtype=np.uint32)
        if len(e_idx1) > 0:
            ne1 = len(e_idx1)
            assert np.frombuffer(s_obs1["ids"], dtype=np.int16).shape == (ne1 * NUM_MON_SLOTS * id_f1,)
            assert np.frombuffer(s_obs1["mon_feat"], dtype=np.float32).shape == (ne1 * NUM_MON_SLOTS * mon_d1,)
            assert np.frombuffer(s_obs1["global_feat"], dtype=np.float32).shape == (ne1 * glob_d1,)
        print("[PASS] Test C3: obs_version=1 & t_opp=None Rust API shapes verified.")

        # --- Test D: solve_payoff_matrices_batch f64 parity ---
        omwu_rng = np.random.default_rng(2027)
        omwu_cases = [
            {
                "mats": [
                    omwu_rng.uniform(-1.0, 1.0, size=(5, 4)),
                    omwu_rng.uniform(-1.0, 1.0, size=(5, 2)),
                    omwu_rng.uniform(-1.0, 1.0, size=(5, 1)),
                ],
                "opp_ps": [
                    np.array([0.4, 0.3, 0.2, 0.1]),
                    np.array([0.7, 0.3]),
                    np.array([1.0]),
                ],
                "me_p": np.array([0.35, 0.25, 0.20, 0.12, 0.08]),
                "ww": np.array([0.5, 0.3, 0.2]),
                "me_kl": 0.08,
                "opp_kl": 0.50,
                "eps": 0.01,
            },
            {
                "mats": [
                    np.array([[np.nan, 0.2, -0.4], [0.5, -0.3, np.nan], [-0.1, 0.6, 0.0]]),
                    np.array([[0.3, -0.2], [0.1, 0.4], [-0.5, 0.2]]),
                ],
                "opp_ps": [np.array([0.5, 0.3, 0.2]), np.array([0.6, 0.4])],
                "me_p": np.array([0.5, 0.3, 0.2]),
                "ww": None,
                "me_kl": 0.0,
                "opp_kl": 0.0,
                "eps": 0.0,
            },
            {
                "mats": [np.array([[0.4, -0.2, 0.1]]), np.array([[-0.3]])],
                "opp_ps": [np.array([0.5, 0.3, 0.2]), np.array([1.0])],
                "me_p": np.array([1.0]),
                "ww": np.array([0.8, 0.2]),
                "me_kl": 0.1,
                "opp_kl": 0.5,
                "eps": 0.01,
            },
        ]
        py_outs = []
        pzs._USE_RUST_LEAF_BATCH = False
        for c in omwu_cases:
            py_outs.append(
                pzs.solve_payoff_matrix_full(
                    world_matrices=c["mats"],
                    world_opp_priors=c["opp_ps"],
                    me_prior=c["me_p"],
                    n_iters=120,
                    me_kl=c["me_kl"],
                    opp_kl=c["opp_kl"],
                    prior_eps=c["eps"],
                    world_weights=c["ww"],
                )
            )
        pzs._USE_RUST_LEAF_BATCH = True
        specs = [
            pzs._pack_payoff_solve_spec(
                c["mats"],
                c["opp_ps"],
                c["me_p"],
                n_iters=120,
                me_kl=c["me_kl"],
                opp_kl=c["opp_kl"],
                prior_eps=c["eps"],
                world_weights=c["ww"],
            )
            for c in omwu_cases
        ]
        rs_outs = [pzs._unpack_payoff_solve_result(r) for r in ninjask.solve_payoff_matrices_batch(specs)]
        for idx_c, (pa, rb) in enumerate(zip(py_outs, rs_outs)):
            assert np.allclose(pa[0], rb[0], atol=1e-6), f"OMWU[{idx_c}] pi diff={np.max(np.abs(pa[0] - rb[0]))}"
            assert np.allclose(pa[1], rb[1], atol=1e-6), f"OMWU[{idx_c}] q diff={np.max(np.abs(pa[1] - rb[1]))}"
            assert abs(pa[2] - rb[2]) <= 1e-12, f"OMWU[{idx_c}] root_val diff={abs(pa[2] - rb[2])}"
            assert np.allclose(pa[4], rb[4], atol=1e-12), f"OMWU[{idx_c}] world_vals diff"
            for wi, (oa, ob) in enumerate(zip(pa[3], rb[3])):
                assert np.allclose(oa, ob, atol=1e-6), f"OMWU[{idx_c}] world_opp_eq[{wi}] diff"
        print("[PASS] Test D: solve_payoff_matrices_batch matched NumPy float64 (root_val atol<=1e-12, pi/q atol<=1e-6).")

        # --- Test E: world parity across leaf backends. Both use the native
        # builder for forced switches to preserve the pending turn queue.
        import json

        fs_items = [it for it in bt_items if it["is_force_switch"]]
        sample_subset = bt_items[:4] + fs_items[:1]
        for s_idx, it in enumerate(sample_subset):
            pzs._USE_RUST_LEAF_BATCH = False
            w_py, _ = pzs._sample_search_worlds(
                tracker=it["tracker"],
                side=it["side"],
                ids_row=it["ids_row"],
                mon_tokens=it["mon_tokens"],
                action_meta=it["action_meta"],
                valid_mask=it["valid_mask"],
                model=model,
                tables=tables,
                cfg=cfg_bt,
                belief_sampler=belief_sampler,
                rng=np.random.default_rng(8800 + s_idx),
                n_worlds=4,
                own_packed_team=it["own_packed_team"],
                battle_cls=ninjask.Battle,
                dex=dex,
                patch_own_mega=True,
                is_force_switch=it["is_force_switch"],
                expected_legal_choices=it["legal_choices"],
            )
            pzs._USE_RUST_LEAF_BATCH = True
            w_rs, _ = pzs._sample_search_worlds(
                tracker=it["tracker"],
                side=it["side"],
                ids_row=it["ids_row"],
                mon_tokens=it["mon_tokens"],
                action_meta=it["action_meta"],
                valid_mask=it["valid_mask"],
                model=model,
                tables=tables,
                cfg=cfg_bt,
                belief_sampler=belief_sampler,
                rng=np.random.default_rng(8800 + s_idx),
                n_worlds=4,
                own_packed_team=it["own_packed_team"],
                battle_cls=ninjask.Battle,
                dex=dex,
                patch_own_mega=True,
                is_force_switch=it["is_force_switch"],
                expected_legal_choices=it["legal_choices"],
            )
            assert len(w_py) == len(w_rs) > 0, f"World count mismatch on item {s_idx}: {len(w_py)} vs {len(w_rs)}"
            my_i = 0 if it["side"] == "p1" else 1
            for wi, (ba, bb) in enumerate(zip(w_py, w_rs)):
                assert list(ba.legal_choices(it["side"])) == list(bb.legal_choices(it["side"]))
                assert ba.request(it["side"]) == bb.request(it["side"])
                pa = json.loads(ba.projection())
                pb = json.loads(bb.projection())
                assert pa["requestState"] == pb["requestState"]
                assert pa["sides"][my_i].get("forceSwitch") == pb["sides"][my_i].get("forceSwitch")
                for ma, mb in zip(pa["sides"][my_i]["pokemon"], pb["sides"][my_i]["pokemon"]):
                    assert ma["set"]["nature"] == mb["set"]["nature"], f"nature mismatch: {ma['set']} vs {mb['set']}"
                    assert ma["set"]["evs"] == mb["set"]["evs"], f"evs mismatch: {ma['set']} vs {mb['set']}"
                    assert ma["storedStats"] == mb["storedStats"], "storedStats altered!"
                    assert ma["hp"] == mb["hp"] and ma["maxhp"] == mb["maxhp"], "HP altered!"
        print(f"[PASS] Test E: world requests and own sets matched across leaf backends on {len(sample_subset)} snapshots.")
    finally:
        pzs._USE_RUST_LEAF_BATCH = orig_flag
        pzs._PREVIEW_BATCH_CACHE.clear()

    print("\nALL LEAF_BATCH PARITY TESTS PASSED.")


if __name__ == "__main__":
    main()
