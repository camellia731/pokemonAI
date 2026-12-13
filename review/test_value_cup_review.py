import numpy as np

from review.value_cup_secrecy import evaluate, responses
from review.value_cup_transfer import transfer


def test_leave_target_out():
    team = "example||i|a|a,b,c,d|Timid"
    edit = {"actor": "example", "move": {"removed": "b", "added": "e"}}
    row = {"original": team, "logs": [edit]}
    assert transfer([row] * 3, 0) == team
    assert transfer([row] * 4, 0) == team.replace("a,b,c,d", "a,e,c,d")
    unchanged = {"original": team.replace("c,d", "c,e"), "logs": []}
    assert transfer([unchanged, row, row, row], 0) == unchanged["original"]


def test_opposite_best_responses():
    x = np.broadcast_to(np.array([[0.9, 0.3], [0.3, 0.9]])[..., None], (2, 3, 2, 2, 4))
    results = evaluate(x)
    np.testing.assert_allclose(results["hidden"], 0.6)
    np.testing.assert_allclose(results["known"], 0.3)
    np.testing.assert_allclose(results["hidden_minus_known"], 0.3)
    np.testing.assert_allclose(evaluate(x[:, :, [0, 0]])["hidden_minus_known"], 0)


def test_seed_cannot_select_its_own_response():
    # Each team variant's good column reverses on the other seed.
    x = np.array([[[[[0, 1], [1, 0]], [[1, 0], [0, 1]]]]], dtype=float)
    results = evaluate(x)
    np.testing.assert_allclose(results["known"], 1)
    np.testing.assert_allclose(results["hidden"], 0.5)
    np.testing.assert_allclose(results["in_sample_gap"], 0)


def test_counter_on_one_row_is_transferred_to_other_rows():
    x = np.array([[0.1, 0.8], [0.7, 0.2], [0.4, 0.6]])[..., None]
    results = responses(np.broadcast_to(x, (1, 2, 3, 2, 4)))
    np.testing.assert_allclose(results["moves_vs_original"], 0.7)
    np.testing.assert_allclose(results["moves_vs_moves"], 0.2)
    np.testing.assert_allclose(results["moves_lost_on_retarget"], 0.5)
    np.testing.assert_allclose(results["lookup_vs_moves"], 0.6)
