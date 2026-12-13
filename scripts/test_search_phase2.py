"""CPU checks for preview beliefs, forced switches, search depth and paired evaluation."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import ninjask
from pokezero.catalog import build_catalog, load_format_json
from pokezero.eval_search import evaluate_search_paired_crossover, evaluate_search_paired_crossover_multiprocess
from pokezero.model import encode_tracker_battle_obs, load_checkpoint, model_obs_version
from pokezero.search import (
    BeliefSampler,
    OpponentSetCatalog,
    SearchConfig,
    _parse_preview_choice_indices,
    _sample_foe_brought_sets,
    build_conditioned_foe_brought_weights,
    detect_foe_lead_idx,
    search_1ply_decision,
    search_1ply_decisions_batch,
    search_preview_decisions_batch,
)
from pokezero.search_distill import collect_search_distill_data
from pokezero.train import _load_teams


FMT_JSON = Path("pokezero/champions/local/gen9championsbssregmc.json")
EMB_NPZ = Path("pokezero/champions/local/pokezero-embeddings-gen9championsbssregmc.npz")
TRAIN_POOL = Path("artifacts/singles_pool_train_v2.txt")
VAL_POOL = Path("artifacts/singles_pool_val_v2.txt")
CKPT_14 = Path("checkpoints/layer1_expert_4090/gen_14/distilled.pt")


@pytest.mark.parametrize("ply", [1, 2])
def test_single_turn_preserves_opponent_catalog_exclusion(ply):
    tracker = Mock(spec=["world"])
    tracker.world.return_value = None
    sampler = Mock(available=True)
    sampler.sample_assumptions_json.return_value = "{}"
    result = search_1ply_decision(
        tracker=tracker, opp_public_tracker=None, side="p1", legal_choices=["move 1", "move 2"],
        valid_mask=np.ones(2, dtype=bool), prior_probs=np.array([0.3, 0.7]), prior_value=0.0,
        action_meta=None, action_calc=None, ids_row=None, mon_tokens=None, model=None,
        tables=None, device=torch.device("cpu"), rng=np.random.default_rng(17),
        cfg=SearchConfig(ply=ply, worlds=2, sample_foe_brought=False),
        belief_sampler=sampler, belief_logits_np=(), exclude_team_key="held-out",
    )
    calls = sampler.sample_assumptions_json.call_args_list
    assert [c.kwargs["exclude_team_key"] for c in calls] == ["held-out", "held-out"]
    assert not result.used_search and result.chosen_idx == 1


@pytest.fixture(scope="module")
def search_env():
    device = torch.device("cpu")
    dex = ninjask.Dex.load(str(FMT_JSON))
    format_data = load_format_json(str(FMT_JSON))
    train_teams = _load_teams(str(TRAIN_POOL))
    val_teams = _load_teams(str(VAL_POOL))
    model, _ = load_checkpoint(CKPT_14, map_location=device, npz_path=str(EMB_NPZ))
    model.to(device)
    model.eval()
    tables = model.compute_entity_tables()
    catalog = build_catalog(format_data)
    set_cat = OpponentSetCatalog.from_team_pools(
        catalog, format_data, human_teams=train_teams, ai_teams=(), human_weight=1.0, ai_weight=0.0
    )
    belief_sampler = BeliefSampler(catalog=catalog, format_data=format_data, set_catalog=set_cat)
    return device, dex, format_data, train_teams, val_teams, model, tables, belief_sampler


def test_step_2a(search_env):
    device, dex, _, _, val_teams, model, tables, belief_sampler = search_env
    print("\n=== [Test 2a] Preview brought prior & conditioning ===", flush=True)
    assert _parse_preview_choice_indices("team 416") == (3, (0, 3, 5))
    assert _parse_preview_choice_indices("team 251") == (1, (0, 1, 4))

    t1, t2 = val_teams[0], val_teams[1]
    b = ninjask.Battle(dex, t1, t2, 7101)
    b.set_logging(True)
    tr_p1 = ninjask.Tracker(dex, "p1")
    opp_pub_p1 = ninjask.Tracker(dex, "p2")
    tr_p1.feed(b.log("p1", 0))
    tr_p1.feed_battle(b)
    opp_pub_p1.feed(b.log("spectator", 0))
    opp_pub_p1.feed_battle(b)

    obs_v = model_obs_version(model)
    ids, mf, gf, am, ac = encode_tracker_battle_obs(tr_p1, b, True, False, obs_v, include_calc=True)
    ids_t = torch.as_tensor(ids[None], dtype=torch.long)
    mf_t = torch.as_tensor(mf[None], dtype=torch.float32)
    gf_t = torch.as_tensor(gf[None], dtype=torch.float32)
    am_t = torch.as_tensor(am, dtype=torch.long)
    ac_t = torch.as_tensor(ac, dtype=torch.float32)
    val_t, _, h_sp, mtok, oact = model.encode_state(ids_t, mf_t, gf_t, tables, need_value=True, need_aux=False)
    logits = model.score_actions(
        ids=ids_t,
        mv_tab=tables[1],
        h_sp=h_sp,
        mon_tokens=mtok,
        own_active=oact,
        action_meta=am_t,
        action_calc=ac_t,
        group_idx=torch.zeros(len(am), dtype=torch.long),
        cand_len=torch.tensor([len(am)], dtype=torch.long),
    ).detach().numpy()
    logits -= logits.max()
    prior_p = np.exp(logits)
    prior_p /= prior_p.sum()

    cfg = SearchConfig(
        ply=1,
        worlds=2,
        preview_search=True,
        preview_max_me=3,
        preview_max_opp=3,
        preview_worlds=2,
        preview_rollout_turns=15,
        preview_crn=True,
        preview_opp_eq_blend=0.60,
        use_preview_brought_prior=True,
        foe_brought_uniform_floor=0.30,
    )
    pv_item = {
        "tracker": tr_p1,
        "opp_public_tracker": opp_pub_p1,
        "side": "p1",
        "legal_choices": b.legal_choices("p1"),
        "valid_mask": np.ones(len(am), dtype=bool),
        "prior_probs": prior_p,
        "prior_value": float(val_t[0].item()),
        "action_meta": am,
        "ids_row": ids,
        "mon_tokens": mtok,
        "own_packed_team": t1,
    }
    pv_res = search_preview_decisions_batch(
        [pv_item],
        model=model,
        tables=tables,
        device=device,
        cfg=cfg,
        belief_sampler=belief_sampler,
        rng=np.random.default_rng(123),
        battle_cls=ninjask.Battle,
        batch_cls=ninjask.Batch,
        dex=dex,
        rollout_n_env=32,
    )[0]
    pv_res_repeat = search_preview_decisions_batch(
        [pv_item],
        model=model,
        tables=tables,
        device=device,
        cfg=cfg,
        belief_sampler=belief_sampler,
        rng=np.random.default_rng(123),
        battle_cls=ninjask.Battle,
        batch_cls=ninjask.Batch,
        dex=dex,
        rollout_n_env=32,
    )[0]
    pv_res_raw_only = search_preview_decisions_batch(
        [pv_item],
        model=model,
        tables=tables,
        device=device,
        cfg=dataclasses.replace(cfg, preview_opp_eq_blend=0.0),
        belief_sampler=belief_sampler,
        rng=np.random.default_rng(123),
        battle_cls=ninjask.Battle,
        batch_cls=ninjask.Batch,
        dex=dex,
        rollout_n_env=32,
    )[0]
    rng = np.random.default_rng(123)
    assert pv_res.used_search
    assert np.allclose(pv_res.probs, pv_res_repeat.probs)
    assert pv_res.opp_preview_orders is not None and pv_res_raw_only.opp_preview_orders is not None
    assert len(pv_res.opp_preview_orders) == 60, f"Expected 60 orders, got {len(pv_res.opp_preview_orders)}"
    assert abs(sum(pv_res.opp_preview_orders.values()) - 1.0) < 1e-5
    max_blend_diff = max(
        abs(pv_res.opp_preview_orders[k] - pv_res_raw_only.opp_preview_orders[k])
        for k in pv_res.opp_preview_orders
    )
    assert max_blend_diff > 1e-4, f"Expected preview eq blend to shift opp_preview_orders, diff={max_blend_diff}"

    # Step Turn 1 with specific foe lead and check unseen-only keys + floor + lead conditioning
    b.choose("p1", "team 123")
    b.choose("p2", "team 416")
    lines = b.log("p1", 0)
    tr_p1.feed(lines)
    tr_p1.feed_battle(b)
    lead_idx = detect_foe_lead_idx(tr_p1)
    assert lead_idx == 3, f"Expected foe lead idx 3, got {lead_idx}"

    w = build_conditioned_foe_brought_weights(
        pv_res.opp_preview_orders, tr_p1, foe_lead_idx=lead_idx, uniform_floor=0.30
    )
    assert w is not None and len(w) == 10  # C(5 unseen, 2) = 10
    assert all(isinstance(k, tuple) and len(k) == 2 and lead_idx not in k for k in w)
    assert min(w.values()) >= (0.30 / len(w)) - 1e-6

    # Verify _sample_foe_brought_sets consumes w cleanly
    sampled = _sample_foe_brought_sets([lead_idx], [0, 1, 2, 4, 5], 3, 8, rng, combo_weights=w)
    assert len(sampled) == 8 and all(len(s) == 3 and lead_idx in s for s in sampled)
    print("PASS: Step 2a OK", flush=True)


def test_step_2b(search_env):
    device, dex, format_data, train_teams, val_teams, model, tables, belief_sampler = search_env
    print("\n=== [Test 2b] forceSwitch search & distill unlock ===", flush=True)
    obs_v = model_obs_version(model)
    tested_fs = 0
    for gi in range(30):
        t1, t2 = val_teams[gi], val_teams[(gi + 5) % len(val_teams)]
        b = ninjask.Battle(dex, t1, t2, 7200 + gi)
        b.set_logging(True)
        trs = {"p1": ninjask.Tracker(dex, "p1"), "p2": ninjask.Tracker(dex, "p2")}
        pubs = {"p1": ninjask.Tracker(dex, "p2"), "p2": ninjask.Tracker(dex, "p1")}
        seen = {"p1": 0, "p2": 0}
        spec_seen = {"p1": 0, "p2": 0}
        for _ in range(100):
            if b.ended:
                break
            for s in ("p1", "p2"):
                if not b.needs_choice(s):
                    continue
                sp_l = b.log("spectator", spec_seen[s])
                spec_seen[s] = b.log_len()
                if sp_l:
                    pubs[s].feed(sp_l)
                l_s = b.log(s, seen[s])
                seen[s] = b.log_len()
                if l_s:
                    trs[s].feed(l_s)
                trs[s].feed_battle(b)
                req = json.loads(b.request(s) or "{}")
                legal = list(b.legal_choices(s))
                if req.get("forceSwitch") and len(legal) >= 2 and tested_fs < 6:
                    ids, mf, gf, am, ac = encode_tracker_battle_obs(
                        trs[s], b, False, True, obs_v, include_calc=True
                    )
                    ids_t = torch.as_tensor(ids[None], dtype=torch.long)
                    mf_t = torch.as_tensor(mf[None], dtype=torch.float32)
                    gf_t = torch.as_tensor(gf[None], dtype=torch.float32)
                    am_t = torch.as_tensor(am, dtype=torch.long)
                    ac_t = torch.as_tensor(ac, dtype=torch.float32)
                    val_t, _, h_sp, mtok, oact = model.encode_state(
                        ids_t, mf_t, gf_t, tables, need_value=True, need_aux=False
                    )
                    logits = model.score_actions(
                        ids=ids_t, mv_tab=tables[1], h_sp=h_sp, mon_tokens=mtok, own_active=oact,
                        action_meta=am_t, action_calc=ac_t,
                        group_idx=torch.zeros(len(am), dtype=torch.long),
                        cand_len=torch.tensor([len(am)], dtype=torch.long),
                    ).detach().numpy()
                    logits -= logits.max()
                    p_raw = np.exp(logits); p_raw /= p_raw.sum()
                    cfg = SearchConfig(ply=1, worlds=2, settle_turns=1, search_force_switch=True)
                    res = search_1ply_decisions_batch(
                        [
                            {
                                "tracker": trs[s],
                                "opp_public_tracker": pubs[s],
                                "side": s,
                                "legal_choices": legal,
                                "valid_mask": np.ones(len(legal), dtype=bool),
                                "prior_probs": p_raw,
                                "prior_value": float(val_t[0].item()),
                                "action_meta": am,
                                "action_calc": ac,
                                "ids_row": ids,
                                "mon_tokens": mtok,
                                "own_packed_team": t1 if s == "p1" else t2,
                                "is_force_switch": True,
                            }
                        ],
                        model=model,
                        tables=tables,
                        device=device,
                        cfg=cfg,
                        belief_sampler=belief_sampler,
                        rng=np.random.default_rng(100 + tested_fs),
                        battle_cls=ninjask.Battle,
                        dex=dex,
                    )[0]
                    assert res.used_search, f"forceSwitch not searched at {tested_fs}"
                    assert res.worlds_built >= 1
                    assert np.isfinite(res.probs).all() and abs(float(res.probs.sum()) - 1.0) < 1e-4
                    tested_fs += 1
                b.choose_index(s, 0)
            if tested_fs >= 6:
                break
        if tested_fs >= 6:
            break
    assert tested_fs >= 4, f"Only tested {tested_fs} forceSwitch states"

    # Verify distill collection searches forceSwitch
    buf, cstats = collect_search_distill_data(
        battle_cls=ninjask.Battle,
        tracker_cls=ninjask.Tracker,
        dex=dex,
        teacher_model=model,
        human_teams=train_teams,
        ai_teams=[],
        format_data=format_data,
        device=device,
        search_cfg=SearchConfig(
            ply=1,
            worlds=2,
            settle_turns=1,
            preview_search=False,
            search_force_switch=True,
            use_preview_brought_prior=True,
            use_belief_filter=True,
        ),
        n_games=4,
        seed=8801,
        batch_cls=ninjask.Batch,
        human_anchor_ratio=1.0,
        opponent_search_ratio=1.0,
        parallel_games=4,
    )
    assert buf.size > 0
    assert cstats["force_switch_searched"] > 0, f"Expected force_switch_searched > 0, got {cstats}"
    print(f"PASS: Step 2b OK (tested_fs={tested_fs}, distill fs_searched={cstats['force_switch_searched']})", flush=True)


def test_step_2c(search_env):
    device, dex, _, _, val_teams, model, tables, belief_sampler = search_env
    print("\n=== [Test 2c] Selective 2-ply (Single, Batch, Trigger Gate, Horizon, Anti-Strategy-Fusion) ===", flush=True)
    obs_v = model_obs_version(model)
    t1, t2 = val_teams[0], val_teams[1]
    b = ninjask.Battle(dex, t1, t2, 7301)
    b.set_logging(True)
    tr_p1 = ninjask.Tracker(dex, "p1")
    opp_pub = ninjask.Tracker(dex, "p2")
    b.choose("p1", "team 123")
    b.choose("p2", "team 456")
    tr_p1.feed(b.log("p1", 0)); tr_p1.feed_battle(b)
    opp_pub.feed(b.log("spectator", 0)); opp_pub.feed_battle(b)

    legal = list(b.legal_choices("p1"))
    ids, mf, gf, am, ac = encode_tracker_battle_obs(tr_p1, b, False, False, obs_v, include_calc=True)
    ids_t = torch.as_tensor(ids[None], dtype=torch.long)
    mf_t = torch.as_tensor(mf[None], dtype=torch.float32)
    gf_t = torch.as_tensor(gf[None], dtype=torch.float32)
    am_t = torch.as_tensor(am, dtype=torch.long)
    ac_t = torch.as_tensor(ac, dtype=torch.float32)
    val_t, _, h_sp, mtok, oact = model.encode_state(ids_t, mf_t, gf_t, tables, need_value=True, need_aux=False)
    logits = model.score_actions(
        ids=ids_t, mv_tab=tables[1], h_sp=h_sp, mon_tokens=mtok, own_active=oact,
        action_meta=am_t, action_calc=ac_t,
        group_idx=torch.zeros(len(am), dtype=torch.long),
        cand_len=torch.tensor([len(am)], dtype=torch.long),
    ).detach().numpy()
    logits -= logits.max()
    prior_p = np.exp(logits); prior_p /= prior_p.sum()

    # 1. Batch & Single Selective 2-ply parity + finite values
    cfg_2ply = SearchConfig(
        ply=2,
        worlds=2,
        settle_turns=2,
        max_me_actions=6,
        max_opp_actions=3,
        ply2_max_me_root=2,
        ply2_max_opp_root=2,
        ply2_max_me_child=3,
        ply2_max_opp_child=2,
        ply2_q_margin=2.0,
    )
    res_single = search_1ply_decision(
        tracker=tr_p1,
        opp_public_tracker=opp_pub,
        side="p1",
        legal_choices=legal,
        valid_mask=np.ones(len(legal), dtype=bool),
        prior_probs=prior_p,
        prior_value=float(val_t[0].item()),
        action_meta=am,
        action_calc=ac,
        ids_row=ids,
        mon_tokens=mtok,
        model=model,
        tables=tables,
        device=device,
        cfg=cfg_2ply,
        belief_sampler=belief_sampler,
        rng=np.random.default_rng(999),
        own_packed_team=t1,
        battle_cls=ninjask.Battle,
        dex=dex,
    )
    assert res_single.used_search and res_single.used_ply2
    assert -1.0 <= res_single.root_value <= 1.0
    assert np.isfinite(res_single.probs).all() and abs(float(res_single.probs.sum()) - 1.0) < 1e-4

    # 2. Tightened 2-ply gate checks (switch / far-Q status skip; close Q or tactical within 0.28 fires)
    am_switch_only = am.copy()
    am_switch_only[:, 0] = 2  # mark all options as generic switches -> must NOT trigger when q_gap > margin
    ac_attack_only = ac.copy()
    ac_attack_only[:, 3] = 1.0
    cfg_skip = dataclasses.replace(cfg_2ply, ply2_q_margin=-10.0, ply2_tactical_q_margin=0.28, max_me_actions=2)
    res_skip = search_1ply_decisions_batch(
        [
            {
                "tracker": tr_p1,
                "opp_public_tracker": opp_pub,
                "side": "p1",
                "legal_choices": legal,
                "valid_mask": np.ones(len(legal), dtype=bool),
                "prior_probs": prior_p,
                "prior_value": float(val_t[0].item()),
                "action_meta": am_switch_only,
                "action_calc": ac_attack_only,
                "ids_row": ids,
                "mon_tokens": mtok,
                "own_packed_team": t1,
            }
        ],
        model=model,
        tables=tables,
        device=device,
        cfg=cfg_skip,
        belief_sampler=belief_sampler,
        rng=np.random.default_rng(1001),
        battle_cls=ninjask.Battle,
        dex=dex,
    )[0]
    assert res_skip.used_search and (not res_skip.used_ply2), "Trigger gate should have skipped 2-ply on generic switch!"

    # Check _has_tactical_top_cand directly for bad Q-gap skip vs close tactical fire
    import pokezero.search as pzs
    fake_world_req = json.dumps({"active": [{"moves": [{"id": "thunderbolt"}, {"id": "protect"}, {"id": "dracometeor"}, {"id": "stealthrock"}]}]})
    class _FakeWorld:
        def request(self, _s):
            return fake_world_req
    top_loc = np.asarray([0, 1, 2], dtype=np.int64)
    me_c = np.asarray([0, 1, 2], dtype=np.int64)
    fake_meta = np.asarray([[1, 0, 0, 0, 0], [1, 0, 0, 1, 0], [2, 1, 0, 0, 0]], dtype=np.int8)
    fake_calc = np.ones((3, 30), dtype=np.float32)
    assert not pzs._has_tactical_top_cand(top_loc, me_c, np.asarray([0.8, 0.2, 0.7], dtype=np.float32), fake_meta, fake_calc, _FakeWorld(), "p1", 0.28)
    assert pzs._has_tactical_top_cand(top_loc, me_c, np.asarray([0.8, 0.6, 0.3], dtype=np.float32), fake_meta, fake_calc, _FakeWorld(), "p1", 0.28)
    fake_tera_meta = np.asarray([[1, 0, 0, 0, 0], [3, 0, 0, 0, 1], [2, 1, 0, 0, 0]], dtype=np.int8)
    assert not pzs._has_tactical_top_cand(top_loc, me_c, np.asarray([0.8, 0.6, 0.3], dtype=np.float32), fake_tera_meta, fake_calc, _FakeWorld(), "p1", 0.28)
    assert pzs._is_force_switch_choices(["switch 2", "switch 3"])
    assert not pzs._is_force_switch_choices(["move 1", "switch 2"])

    # Check _hp_band_4 & move-order public signature
    assert pzs._hp_band_4({"hp": 0, "maxhp": 100, "fainted": True}) == 0
    assert pzs._hp_band_4({"hp": 25, "maxhp": 100, "fainted": False}) == 1
    assert pzs._hp_band_4({"hp": 41, "maxhp": 100, "fainted": False}) == 2
    assert pzs._hp_band_4({"hp": 67, "maxhp": 100, "fainted": False}) == 2
    assert pzs._hp_band_4({"hp": 100, "maxhp": 100, "fainted": False}) == 3
    sig_fast = pzs._extract_public_turn_sig(["|move|p1a: a|Move1|p2a: b", "|move|p2a: b|Move2|p1a: a"], tr_p1, "p1", False, legal)
    sig_slow = pzs._extract_public_turn_sig(["|move|p2a: b|Move2|p1a: a", "|move|p1a: a|Move1|p2a: b"], tr_p1, "p1", False, legal)
    assert sig_fast != sig_slow, "Move order must distinguish public signatures!"

    # 3. Verify Anti-Strategy-Fusion public observation bucketing & horizon parity via instrumentation
    seen_buckets = []
    seen_settle_2 = []
    orig_solve_full = pzs.solve_payoff_matrix_full
    orig_settle = pzs._settle_and_eval_leaves_batched

    def spy_solve_full(*args, **kwargs):
        out = orig_solve_full(*args, **kwargs)
        if kwargs.get("world_weights") is not None:
            seen_buckets.append(len(kwargs["world_matrices"]))
        return out

    def spy_settle(leaves, **kwargs):
        seen_settle_2.append(int(kwargs["settle_turns"]))
        return orig_settle(leaves, **kwargs)

    # Create a custom item forcing identical public obs across 2 worlds (opp_moves deterministic via same team & seed)
    pzs.solve_payoff_matrix_full = spy_solve_full
    pzs._settle_and_eval_leaves_batched = spy_settle
    try:
        res_spy = search_1ply_decisions_batch(
            [
                {
                    "tracker": tr_p1,
                    "opp_public_tracker": opp_pub,
                    "side": "p1",
                    "legal_choices": legal,
                    "valid_mask": np.ones(len(legal), dtype=bool),
                    "prior_probs": prior_p,
                    "prior_value": float(val_t[0].item()),
                    "action_meta": am,
                    "action_calc": ac,
                    "ids_row": ids,
                    "mon_tokens": mtok,
                    "own_packed_team": t1,
                }
            ],
            model=model,
            tables=tables,
            device=device,
            cfg=dataclasses.replace(cfg_2ply, worlds=3, ply2_q_margin=2.0),
            _python_leaves=True,  # Spy on every settle horizon, including the root.
            belief_sampler=belief_sampler,
            rng=np.random.default_rng(1234),
            battle_cls=ninjask.Battle,
            dex=dex,
        )[0]
        assert res_spy.used_ply2
        assert max(seen_buckets, default=0) >= 2, f"Expected merged public-obs bucket with >=2 sub-worlds, got {seen_buckets}"
        assert seen_settle_2 == [2, 1], f"Expected Stage1 settle=2 and Stage2 settle=1 (horizon parity!), got {seen_settle_2}"

        # 4. Endgame 3-ply test: must NOT fire at total_alive == 6, MUST fire at total_alive <= 4 with [3, 2, 1] settle parity
        cfg_p3 = dataclasses.replace(cfg_2ply, worlds=2, settle_turns=3, ply2_q_margin=2.0, ply3_endgame_max_alive=4)
        res_early = search_1ply_decisions_batch(
            [
                {
                    "tracker": tr_p1,
                    "opp_public_tracker": opp_pub,
                    "side": "p1",
                    "legal_choices": legal,
                    "valid_mask": np.ones(len(legal), dtype=bool),
                    "prior_probs": prior_p,
                    "prior_value": float(val_t[0].item()),
                    "action_meta": am,
                    "action_calc": ac,
                    "ids_row": ids,
                    "mon_tokens": mtok,
                    "own_packed_team": t1,
                }
            ],
            model=model,
            tables=tables,
            device=device,
            cfg=cfg_p3,
            _python_leaves=True,
            belief_sampler=belief_sampler,
            rng=np.random.default_rng(222),
            battle_cls=ninjask.Battle,
            dex=dex,
        )[0]
        assert res_early.used_ply2 and (not res_early.used_ply3), "3-ply must NOT fire when total_alive == 6!"

        # Find a real endgame state with total_alive <= 4 and >=2 legal choices
        found_endgame = False
        for gi in range(20):
            be = ninjask.Battle(dex, val_teams[gi], val_teams[(gi + 2) % len(val_teams)], 7400 + gi)
            be.set_logging(True)
            tre = ninjask.Tracker(dex, "p1")
            oppe = ninjask.Tracker(dex, "p2")
            se_p1, se_sp = 0, 0
            for _ in range(100):
                if be.ended:
                    break
                if be.needs_choice("p1"):
                    sp_l = be.log("spectator", se_sp); se_sp = be.log_len()
                    if sp_l: oppe.feed(sp_l)
                    l1 = be.log("p1", se_p1); se_p1 = be.log_len()
                    if l1: tre.feed(l1)
                    tre.feed_battle(be)
                    rq = json.loads(be.request("p1") or "{}")
                    leg_e = list(be.legal_choices("p1"))
                    tot_al = pzs._count_public_total_alive(tre)
                    if not rq.get("teamPreview") and not rq.get("forceSwitch") and len(leg_e) >= 2 and tot_al is not None and 2 < tot_al <= 4:
                        e_ids, e_mf, e_gf, e_am, e_ac = encode_tracker_battle_obs(tre, be, False, False, obs_v, include_calc=True)
                        e_val_t, _, e_hsp, e_mt, e_oa = model.encode_state(
                            torch.as_tensor(e_ids[None], dtype=torch.long),
                            torch.as_tensor(e_mf[None], dtype=torch.float32),
                            torch.as_tensor(e_gf[None], dtype=torch.float32),
                            tables,
                            need_value=True,
                            need_aux=False,
                        )
                        e_lg = model.score_actions(
                            ids=torch.as_tensor(e_ids[None], dtype=torch.long),
                            mv_tab=tables[1],
                            h_sp=e_hsp,
                            mon_tokens=e_mt,
                            own_active=e_oa,
                            action_meta=torch.as_tensor(e_am, dtype=torch.long),
                            action_calc=torch.as_tensor(e_ac, dtype=torch.float32),
                            group_idx=torch.zeros(len(e_am), dtype=torch.long),
                            cand_len=torch.tensor([len(e_am)], dtype=torch.long),
                        ).detach().numpy()
                        e_lg -= e_lg.max()
                        e_pr = np.exp(e_lg); e_pr /= e_pr.sum()
                        seen_settle_2.clear()
                        res_p3 = search_1ply_decisions_batch(
                            [
                                {
                                    "tracker": tre,
                                    "opp_public_tracker": oppe,
                                    "side": "p1",
                                    "legal_choices": leg_e,
                                    "valid_mask": np.ones(len(leg_e), dtype=bool),
                                    "prior_probs": e_pr,
                                    "prior_value": float(e_val_t[0].item()),
                                    "action_meta": e_am,
                                    "action_calc": e_ac,
                                    "ids_row": e_ids,
                                    "mon_tokens": e_mt,
                                    "own_packed_team": val_teams[gi],
                                }
                            ],
                            model=model,
                            tables=tables,
                            device=device,
                            cfg=cfg_p3,
                            _python_leaves=True,
                            belief_sampler=belief_sampler,
                            rng=np.random.default_rng(777),
                            battle_cls=ninjask.Battle,
                            dex=dex,
                        )[0]
                        if res_p3.used_ply3:
                            assert np.isfinite(res_p3.probs).all() and abs(float(res_p3.probs.sum()) - 1.0) < 1e-4
                            assert -1.0 <= res_p3.root_value <= 1.0
                            assert seen_settle_2 == [3, 2, 1], f"Expected 3-ply settle horizon [3, 2, 1], got {seen_settle_2}"
                            found_endgame = True
                            break
                for sd in ("p1", "p2"):
                    if be.needs_choice(sd):
                        be.choose_index(sd, 0)
            if found_endgame:
                break
        assert found_endgame, "Could not exercise Endgame 3-ply on a real ninjask battle"
    finally:
        pzs.solve_payoff_matrix_full = orig_solve_full
        pzs._settle_and_eval_leaves_batched = orig_settle

    print("PASS: Step 2c + Endgame 3-ply OK (settle_horizon=[3, 2, 1])", flush=True)


def test_asymmetric_paired_evaluation(search_env):
    device, dex, format_data, train_teams, val_teams, model, _, _ = search_env
    # 1. Single-process asymmetric same-model H2H
    cfg_a = SearchConfig(
        ply=2,
        worlds=2,
        settle_turns=2,
        preview_search=True,
        preview_worlds=2,
        preview_max_me=3,
        preview_max_opp=3,
        preview_rollout_turns=15,
        use_belief_filter=True,
        use_preview_brought_prior=True,
        search_force_switch=True,
        ply2_q_margin=2.0,
    )
    cfg_b = dataclasses.replace(
        cfg_a, ply=1, use_preview_brought_prior=False, search_force_switch=False
    )
    res_1w = evaluate_search_paired_crossover(
        model_a=model,
        model_b=model,
        val_teams=val_teams,
        train_teams=train_teams,
        format_data=format_data,
        dex=dex,
        device=device,
        search_cfg=cfg_a,
        search_cfg_b=cfg_b,
        n_pairs=2,
        wave_games=4,
        seed=501,
    )
    assert res_1w["overall"]["pairs"] == 2
    assert res_1w["health_a"]["ply2_triggered"] > 0

    # 2. Spawn multiprocess (2 workers) asymmetric same-model H2H
    res_2w = evaluate_search_paired_crossover_multiprocess(
        model_a_path=CKPT_14,
        model_b_path=CKPT_14,
        format_json_path=FMT_JSON,
        embeddings_path=EMB_NPZ,
        val_teams=val_teams,
        train_teams=train_teams,
        device=device,
        search_cfg=cfg_a,
        search_cfg_b=cfg_b,
        n_pairs=2,
        wave_games=4,
        seed=502,
        n_workers=2,
    )
    assert res_2w["overall"]["pairs"] == 2 and res_2w["workers"] == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
