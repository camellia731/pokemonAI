"""Fast checks on split isolation, label alignment and the frozen baseline."""

from itertools import combinations

import pytest
import torch

from experiments.condition_search.discover import Lab, player, read
from experiments.preview_learn.audit import challenger, points, summarize
from experiments.preview_learn.data import OUT, PREVIOUS
from experiments.preview_learn.fit import features, fit, rewards
from pokezero.direct_player import _public
from pokezero.lineup_search import preview_orders


def test_split_blocks_are_disjoint():
    split = read(OUT / "split.json")
    split["lead"] = read(OUT / "lead_split.json")
    seen = []
    for name, blocks in split.items():
        teams = set()
        for b in blocks:
            left, right = b[0][0], b[2][0]
            a, c = b[0][1], b[1][1]
            assert b == [[left, a], [left, c], [right, a], [right, c]]
            teams.update(map(_public, [left, right, a, c]))
        if name != "league":
            assert len(teams) == 4 * len(blocks)
        seen.append(teams)
    assert all(a.isdisjoint(b) for a, b in combinations(seen, 2))


def test_pair_scores_and_relative_fit():
    s = rewards(["WWLD" + "WL" * 58])[0]
    assert s[:3].tolist() == [1.0, 0.25, 0.5]
    with pytest.raises(ValueError):
        rewards(["X" * 120])
    x = torch.tensor([[[-1.0, 0.0], [1.0, 0.0]], [[0.0, -1.0], [0.0, 1.0]]], dtype=torch.double)
    y = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.double)
    w = fit(x, y, 1.0)
    assert w[0] > 0 and w[1] < 0
    assert torch.allclose(w, fit(x, y + torch.tensor([[1.0], [-3.0]]), 1.0))


def test_observation_and_update():
    lab, old = Lab(), player()
    result = read(OUT / "fit.json")
    new = challenger(result)
    changed = [
        k for k, w in old.net.state_dict().items() if not torch.equal(w, new.net.state_dict()[k])
    ]
    assert changed == ["preview_head2.weight"]
    # Change a hidden opponent set without changing its public six.
    sample = read(PREVIOUS / "panel.json")[0]
    t = sample["foe"]
    pairs = [(t, opp) for opp in [sample["team"], sample["variants"][0]]]
    f = features(lab, old, pairs, result["orders"])
    torch.testing.assert_close(f[0], f[1])
    for p in (old, new):
        orders, (rank, _) = preview_orders(lab.dex, p, *pairs[0])
        assert orders == result["orders"]
        assert (
            orders[(f[0] @ p.net.preview_head2.weight.detach().double().flatten()).argmax()]
            == rank[0]
        )


def test_locked_audit():
    split = read(OUT / "split.json")
    logs = [r for i in range(4) for r in read(OUT / f"audit{i}.json")]
    assert sorted(b["index"] for b in logs) == list(
        range(len(split["test"]) + len(split["league"]))
    )
    for block in logs:
        rows = block["rows"]
        for i, r in enumerate(rows):
            for j, k in enumerate(("old", "new")):
                assert len(r["free"][j]) == 16
                assert r["finalists"][j] == max(r[k], key=lambda m: points(r["scout"][m]))
                assert r["swapped"][j] == rows[i ^ 1][k][0]
                assert all(len(r[m][j]) == 8 for m in ("search", "runner_up", "wrong_foe"))
    test = [b["rows"] for b in logs if b["index"] < len(split["test"])]
    assert summarize(test, "free") == read(OUT / "summary.json")["test"]["free"]


def test_lead_only_keeps_every_trio():
    from experiments.preview_learn.lead import rotations

    cols = rotations(read(OUT / "fit.json")["orders"])
    assert cols.shape == (20, 3) and sorted(cols.flatten().tolist()) == list(range(60))
    logs = [r for i in range(4) for r in read(OUT / f"lead_audit{i}.json")]
    assert sorted(r["index"] for r in logs) == list(range(48))
    for block in logs:
        for row in block["rows"]:
            assert set(row["old"]) == set(row["new"])
            assert all(len(s) == 16 for s in row["lead"])
            if row["old"] == row["new"]:
                assert row["lead"][0] == row["lead"][1]
