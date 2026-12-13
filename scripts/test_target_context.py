"""The drafter must see the same six opponent builds in generation and in replay."""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

import ninjask
from pokezero.teambuilder import (
    NeuralTeamDrafter,
    TeamCatalogIndex,
    encode_team_as_draft_result,
)
from pokezero.teams import parse_packed_team


def test_opponent_context_generation_and_replay():
    path = Path("artifacts/gen9championsbssregmd.json")
    index = TeamCatalogIndex(json.loads(path.read_text(encoding="utf-8")), dex=ninjask.Dex.load(str(path)))
    teams = Path("artifacts/phase2_r2/main.txt").read_text(encoding="utf-8").splitlines()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(84)
        model = NeuralTeamDrafter(index, draft_dim=16).eval()
    check_context(model, index, teams)


def check_context(model, index, teams):
    device = torch.device("cpu")
    table = model.precompute_draft_tables(index, device)
    meta = torch.zeros(model.draft_dim)
    opponent = [index.encode_parsed_mon_ally(m) for m in parse_packed_team(teams[0])]
    assert len(opponent) == 6 and all(opponent)
    contexts = [opponent, opponent[::-1], opponent[:4] + opponent[5:], opponent[:5], opponent[:4], []]
    logits = model.score_species_logits_batch(
        [[] for _ in contexts], [0] * len(contexts), index, meta, device,
        nemesis_mons_list=contexts, precomputed=table,
    )
    np.testing.assert_allclose(logits[0], logits[1], rtol=1e-5, atol=1e-5)
    for missing in (2, 3):
        assert np.max(np.abs(logits[0] - logits[missing])) > 1e-5
    without_context = model.score_species_logits_batch([[]], [0], index, meta, device, precomputed=table)
    np.testing.assert_allclose(logits[-1], without_context[0], rtol=1e-5, atol=1e-5)

    # One actual completion, replayed unchanged while only its conditioning varies.
    rng = np.random.default_rng(37)
    record, = model.redraft_slots_batch(
        [(teams[1], [0], False)], index, meta, rng, device, nemesis_mons_list=[opponent],
        precomputed=table,
    )
    assert record is not None and len(record.slots) == 1 and record.slots[0].nemesis_mons == opponent
    records = [replace(record, slots=[replace(record.slots[0], nemesis_mons=ctx)]) for ctx in contexts]
    batch = model._prepare_replay_batch(records, device)
    assert batch["nem_mask"].sum(1).tolist() == [len(ctx) for ctx in contexts]
    assert batch["nem_sp"][0].tolist() == [mon.eff_sp_cat_id for mon in opponent]
    tables = (*table[:4], table[5], table[4])
    with torch.no_grad():
        lp, ent, count = model._replay_batch_logp_entropy(batch, meta, *tables, nat_tab=table[-1])
        for i, dr in enumerate(records):
            single = model._prepare_replay_batch([dr], device)
            single_lp, single_ent, single_count = model._replay_batch_logp_entropy(
                single, meta, *tables, nat_tab=table[-1],
            )
            torch.testing.assert_close(lp[i], single_lp[0], rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(ent[i], single_ent[0], rtol=1e-5, atol=1e-5)
            assert count[i].item() == single_count[0].item() > 0
    assert torch.isfinite(lp / count).all()
    torch.testing.assert_close(lp[0], lp[1], rtol=1e-5, atol=1e-5)
    for missing in (2, 3):
        assert abs(float(lp[0] - lp[missing])) > 1e-5

    # Counter-BC reconstructs its action record from the packed team.
    encoded = encode_team_as_draft_result(record.packed, index, rng, nemesis_mons=opponent, target_slot_indices=[0])
    assert encoded is not None and encoded.slots[0].nemesis_mons == opponent
    encoded_batch = model._prepare_replay_batch([encoded], device)
    assert torch.equal(batch["nem_sp"][0], encoded_batch["nem_sp"][0])
