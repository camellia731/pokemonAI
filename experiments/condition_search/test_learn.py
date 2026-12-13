"""Replay the saved Drafter proposal experiment without re-running Search."""

from collections import Counter

import pytest
import torch

from experiments.condition_search.discover import INPUT, OUT, Lab, read
from experiments.condition_search.learn import (
    assess,
    keys,
    lookup,
    pack,
    predict,
    proposals,
    signal,
)
from experiments.condition_search.matches import choose, report, schedule
from experiments.condition_search.receivers import receivers
from pokezero.cycle_runner import files_at
from pokezero.direct_draft import _load


def test_interaction_control():
    r = {"values": [[0.25, 0.5], [0.50, 0.75]]}
    assert signal(r).tolist() == [0.0, 0.0]
    r["values"][1][0] = 1.0
    assert signal(r).tolist() == [0.25, -0.25]
    assert choose(
        {"a": {"moves": ["x", "y", "z"], "values": [[], [1, 0.2, 0.5]]}}, [["a", "y"], ["a", "z"]]
    ) == ["a", "z"]


def test_heldout_and_checkpoint():
    torch.set_num_threads(2)
    lab = Lab()
    train = read(OUT / "screen.json")
    test = [r for i in range(4) for r in read(OUT / f"receiver{i}.json")]
    assert Counter(r["actor"] for r in test) == {k: 7 for k in receivers(lab, train)}
    key = lab.helper.base_species_key
    assert not {key(r["actor"]) for r in test} & {key(r["actor"]) for r in train}
    assert all(set(r) == {"actor", "sources", "state", "moves"} for r in keys(test))
    base = read(INPUT.parent / "prepared" / "plan.json")["history"]
    index, model = _load(base, files_at(INPUT), INPUT / "drafter.pt", "cpu")
    meta = model.encode_team_summary(base, index, model.sp_enc())
    batch = pack(lab, index, keys(test))
    with torch.no_grad():
        old = [s.tolist() for s in predict(model, meta, batch)]
        delta = torch.load(OUT / "interaction_weights.pt", map_location="cpu", weights_only=True)
        assert "mv_head.weight" in delta and any(k.startswith("transformer.") for k in delta)
        assert not model.load_state_dict(delta, strict=False).unexpected_keys
        new = [s.tolist() for s in predict(model, meta, batch)]
    methods = {"random": None, "frozen": old, "lookup": lookup(train, keys(test)), "learned": new}
    trials = assess(test, proposals(keys(test), methods))
    assert trials == read(OUT / "interaction_fit.json")["trials"]


def test_comparison():
    plan = read(OUT / "interaction_plan.json")
    assert schedule(Lab()) == plan
    cards = plan["request"]["cards"]
    assert len({tuple(c) for c in cards}) == len(cards)
    groups = {}
    for r in plan["mapping"]:
        _, opp, seed = cards[r["id"]]
        groups.setdefault(r["actor"], set()).add((opp, seed))
    assert len(groups) == 24 and all(len(v) == 1 for v in groups.values())
    assert plan["request"]["worlds"] == 6
    with pytest.raises(ValueError):
        report(plan, [])
    dest = OUT / "interaction_games.json"
    if dest.exists():
        stats = report(plan, read(dest))
        assert len(stats) == 4 and all(v["games"] == 48 for v in stats.values())
