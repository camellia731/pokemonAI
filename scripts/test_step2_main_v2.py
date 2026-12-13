"""CPU checks for augmentation, belief dropout and search distillation."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch

import ninjask
from pokezero import search as pz_search
from pokezero.catalog import load_format_json
from pokezero.model import load_checkpoint
from pokezero.search import SearchConfig
from pokezero.search_distill import (
    SearchDistillBuffer,
    collect_search_distill_data,
    load_mixed_team_pools,
    train_search_distill,
)
from pokezero.teams import TeamSetAugmentor, parse_packed_team, to_id
from pokezero.train import _load_teams, _make_adamw


FMT_JSON = Path("pokezero/champions/local/gen9championsbssregmc.json")
EMB_NPZ = Path("pokezero/champions/local/pokezero-embeddings-gen9championsbssregmc.npz")
TRAIN_POOL = Path("artifacts/singles_pool_train_v2.txt")
CKPT_14 = Path("checkpoints/layer1_expert_4090/gen_14/distilled.pt")


@pytest.fixture(scope="module")
def distill_env():
    return ninjask.Dex.load(str(FMT_JSON)), load_format_json(str(FMT_JSON)), _load_teams(str(TRAIN_POOL))


def test_team_set_augmentor(distill_env):
    dex, format_data, train_teams = distill_env
    print("\n=== [Test 1] TeamSetAugmentor (Train-624 human-set shuffle + 1-slot swap) ===", flush=True)
    aug = TeamSetAugmentor(train_teams, format_data)
    rng = np.random.default_rng(42)

    total_shuffled = 0
    total_swapped = 0
    total_fallbacks = 0
    sample_teams = train_teams[:200]
    for packed in sample_teams:
        orig_items = [to_id(m.item) for m in parse_packed_team(packed) if to_id(m.item)]
        orig_dups = len(orig_items) - len(set(orig_items))
        out, n_sh, n_sw, fb = aug.augment_team(
            packed, rng, set_shuffle_prob=0.50, slot_swap_prob=0.25, dex=dex
        )
        assert not dex.team_problems(out), f"Illegal augmented team: {dex.team_problems(out)}"
        mons = parse_packed_team(out)
        items = [to_id(m.item) for m in mons if to_id(m.item)]
        dups = len(items) - len(set(items))
        assert dups <= orig_dups, f"Item Clause violated beyond original team: {items}"
        bsps = [aug._base_sp(m.species) for m in mons]
        assert len(bsps) == len(set(bsps)), f"Species Clause violated: {bsps}"
        total_shuffled += n_sh
        total_swapped += n_sw
        total_fallbacks += int(fb)

    print(
        f"Augmented 200 teams -> shuffled={total_shuffled}, swapped={total_swapped}, fallbacks={total_fallbacks}",
        flush=True,
    )
    assert total_shuffled > 100, f"Expected >100 shuffled slots, got {total_shuffled}"
    assert total_swapped > 20, f"Expected >20 swapped teams, got {total_swapped}"
    assert total_fallbacks < 4, f"Too many fallbacks ({total_fallbacks}/200)"
    print("PASS: Test 1 TeamSetAugmentor OK", flush=True)


def test_npz_and_belief_bench_drop(distill_env):
    dex, format_data, train_teams = distill_env
    print("\n=== [Test 2] Buffer NPZ roundtrip + Belief unseen bench dropout ===", flush=True)
    device = torch.device("cpu")
    teacher, _ = load_checkpoint(CKPT_14, map_location=device, npz_path=str(EMB_NPZ))
    teacher.eval()
    student, _ = load_checkpoint(CKPT_14, map_location=device, npz_path=str(EMB_NPZ))
    param_before = next(p for p in student.parameters() if p.requires_grad).detach().clone()

    cfg = SearchConfig(
        ply=1,
        worlds=2,
        settle_turns=1,
        preview_search=False,
        search_force_switch=True,
        preview_crn=True,
        use_preview_brought_prior=False,
        use_belief_filter=True,
    )
    buf, cstats = collect_search_distill_data(
        battle_cls=ninjask.Battle,
        tracker_cls=ninjask.Tracker,
        dex=dex,
        teacher_model=teacher,
        human_teams=train_teams,
        ai_teams=[],
        format_data=format_data,
        device=device,
        search_cfg=cfg,
        n_games=4,
        seed=5101,
        batch_cls=ninjask.Batch,
        human_anchor_ratio=1.0,
        opponent_search_ratio=1.0,
        parallel_games=4,
        set_shuffle_prob=0.50,
        slot_swap_prob=0.25,
    )
    assert cstats["slots_shuffled"] > 0, f"Expected slots_shuffled > 0, got {cstats}"
    assert cstats["force_switch_searched"] > 0, f"Expected force_switch_searched > 0, got {cstats}"

    with tempfile.TemporaryDirectory() as tmpd:
        npz_path = Path(tmpd) / "buffer.npz"
        buf.save_npz(npz_path)
        loaded_dict = SearchDistillBuffer.load_npz_dict(npz_path)
        reloaded = SearchDistillBuffer.from_numpy_dicts([loaded_dict])
        assert reloaded.size == buf.size
        assert np.array_equal(reloaded.ids, buf.ids)
        assert np.allclose(reloaded.target_probs_flat, buf.target_probs_flat)
        assert np.array_equal(reloaded.foe_item, buf.foe_item)
        assert np.array_equal(reloaded.used_search, buf.used_search)

    optimizer, _ = _make_adamw(student.parameters(), lr=5e-5, weight_decay=1e-4, device=device)
    logs = train_search_distill(
        student=student,
        teacher=teacher,
        optimizer=optimizer,
        buf=reloaded,
        epochs=1,
        batch_size=64,
        belief_coef=0.12,
        belief_bench_drop=0.25,
        max_kl=0.25,
        rng=np.random.default_rng(77),
        device=device,
    )
    assert len(logs) == 1
    ep = logs[0]
    for key in ("policy_loss", "value_loss", "belief_loss", "belief_item_acc", "belief_top4_recall"):
        assert key in ep and np.isfinite(ep[key]), f"Invalid {key} in epoch log: {ep}"
    param_after = next(p for p in student.parameters() if p.requires_grad).detach()
    assert not torch.equal(param_before, param_after), "Student weights did not update!"
    print(
        f"PASS: Test 2 NPZ + Belief Bench Drop OK "
        f"(slots_shuffled={cstats['slots_shuffled']}, belief_item_acc={ep['belief_item_acc']})",
        flush=True,
    )


def test_intact_loto_and_day1_mode(distill_env):
    dex, format_data, train_teams = distill_env
    print("\n=== [Test 3] Intact-Team Ratio, Symmetric LOTO exclude_team_key, & Day-1 AI-only Mode ===", flush=True)
    device = torch.device("cpu")
    teacher, _ = load_checkpoint(CKPT_14, map_location=device, npz_path=str(EMB_NPZ))
    teacher.eval()
    cfg = SearchConfig(
        ply=1,
        worlds=2,
        settle_turns=1,
        preview_search=True,
        preview_max_me=3,
        preview_max_opp=3,
        preview_worlds=2,
        search_force_switch=True,
        preview_crn=True,
        use_preview_brought_prior=False,
        use_belief_filter=True,
    )

    pv_ex_keys: list[str] = []
    bt_ex_keys: list[str] = []
    orig_pv = pz_search.search_preview_decisions_batch
    orig_bt = pz_search.search_1ply_decisions_batch

    def _spy_pv(items, **kwargs):
        for it in items:
            ex = it.get("exclude_team_key")
            assert ex, f"Missing exclude_team_key in preview search item: {list(it.keys())}"
            pv_ex_keys.append(str(ex))
        return orig_pv(items, **kwargs)

    def _spy_bt(items, **kwargs):
        for it in items:
            ex = it.get("exclude_team_key")
            assert ex, f"Missing exclude_team_key in battle search item: {list(it.keys())}"
            bt_ex_keys.append(str(ex))
        return orig_bt(items, **kwargs)

    with (
        mock.patch("pokezero.search_distill.search_preview_decisions_batch", side_effect=_spy_pv),
        mock.patch("pokezero.search_distill.search_1ply_decisions_batch", side_effect=_spy_bt),
    ):
        buf_mix, cstats_mix = collect_search_distill_data(
            battle_cls=ninjask.Battle,
            tracker_cls=ninjask.Tracker,
            dex=dex,
            teacher_model=teacher,
            human_teams=train_teams[:8],
            ai_teams=train_teams[8:16],
            format_data=format_data,
            device=device,
            search_cfg=cfg,
            n_games=8,
            seed=7101,
            batch_cls=ninjask.Batch,
            human_anchor_ratio=0.50,
            opponent_search_ratio=1.0,
            parallel_games=4,
            preview_n_env=32,
            use_set_catalog=True,
            catalog_ai_weight=0.75,
            set_shuffle_prob=0.50,
            slot_swap_prob=0.25,
            intact_team_prob=0.50,
        )
    assert buf_mix.size > 0
    assert 0 < cstats_mix["intact_games"] < 8, f"Expected mix of intact and augmented games: {cstats_mix}"
    assert len(pv_ex_keys) > 0 and len(bt_ex_keys) > 0

    # Day-1 New Reg mode: empty human_teams, AI-only pool + set augmentation + LOTO catalog
    h_empty, _ = load_mixed_team_pools("", "")
    assert h_empty == []
    buf_day1, cstats_day1 = collect_search_distill_data(
        battle_cls=ninjask.Battle,
        tracker_cls=ninjask.Tracker,
        dex=dex,
        teacher_model=teacher,
        human_teams=[],
        ai_teams=train_teams[8:16],
        format_data=format_data,
        device=device,
        search_cfg=cfg,
        n_games=2,
        seed=7202,
        batch_cls=ninjask.Batch,
        human_anchor_ratio=0.50,
        opponent_search_ratio=1.0,
        parallel_games=2,
        preview_n_env=32,
        use_set_catalog=True,
        catalog_ai_weight=0.75,
        set_shuffle_prob=0.50,
        slot_swap_prob=0.25,
        intact_team_prob=0.40,
    )
    assert buf_day1.size > 0 and cstats_day1["games"] == 2
    print(
        f"PASS: Test 3 OK (intact_games={cstats_mix['intact_games']}/8, "
        f"pv_loto={len(pv_ex_keys)}, bt_loto={len(bt_ex_keys)}, day1_steps={buf_day1.size})",
        flush=True,
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
