"""Compare captured trackers with Batch's independent per-seat observations."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import ninjask
from pokezero.model import encode_tracker_battle_obs
from pokezero.pilot_replay import play

ROOT = Path(__file__).resolve().parents[1] / "artifacts"


class FirstLegal:
    """Record Batch inputs and deterministically take the first legal command."""

    v = 2

    def __init__(self):
        self.net = SimpleNamespace(policy_head2=torch.nn.Identity())
        self.frames = []

    def forward(self, obs):
        self.frames.append(obs)
        scores = self.net.policy_head2(torch.zeros(len(obs["action_meta"]), 1))
        return scores.numpy().ravel(), None


def observed(obs, row):
    lo, hi = obs["offsets"][row : row + 2]
    return {
        "ids": obs["ids"][row],
        "mon_feat": obs["mon_feat"][row],
        "global_feat": obs["global_feat"][row],
        "action_meta": obs["action_meta"][lo:hi],
        "action_calc": obs["action_calc"][lo:hi],
    }


@pytest.mark.parametrize("fixed", [False, True])
def test_tracker_snapshots_match_live_batch(fixed):
    dex = ninjask.Dex.load(str(ROOT / "gen9championsbssregmd.json"))
    a, b = (
        (ROOT / "singles_pool_val_regmd.txt")
        .read_text(encoding="utf8")
        .splitlines()[:2]
    )
    # Fake Out triggers Politoed's Eject Button. Its opponent must wait,
    # then both seats have a fresh decision on the following turn.
    cases = [(b, a, 17), (a, b, 17)]
    if fixed:
        cases = [(*case, 0, 0) for case in cases]
    reference = FirstLegal()
    play(dex, cases, reference, turn_limit=4)
    _, traces = play(dex, cases, FirstLegal(), capture=True, turn_limit=4)

    for game, trace in enumerate(traces):
        assert len(trace) >= 3
        roots = []
        for obs in reference.frames:
            rows = {s: i for i, (g, s) in enumerate(obs["who"].tolist()) if g == game}
            actor = rows.get(game % 2)
            if actor is None or obs["preview"][actor]:
                continue
            left, right = obs["offsets"][actor : actor + 2]
            if right - left > 1:
                roots.append((obs, rows))
        assert len(roots[0][1]) == 2
        for node, (obs, rows) in zip(trace, roots, strict=True):
            assert node.seat == game % 2
            for seat, row in rows.items():
                side = f"p{seat + 1}"
                request = json.loads(node.battle.request(side))
                actual = encode_tracker_battle_obs(
                    node.trackers[seat],
                    node.battle,
                    False,
                    bool(request.get("forceSwitch")),
                    reference.v,
                )
                for got, want in zip(actual, observed(obs, row).values(), strict=True):
                    np.testing.assert_array_equal(got, want)

        # There is no Batch row for the waiting seat at the switch. Check
        # its tracker by applying the switch in the real LeafBatch instead.
        node = trace[1]
        seat = node.seat
        assert node.reply is None and node.battle.turn == 1
        leaves = ninjask.LeafBatch.fork_and_step(
            [node.battle],
            [node.trackers[seat]],
            [node.trackers[1 - seat]],
            [(0, 0, 0, seat, node.choices()[node.choice], None, 17, 1)],
        )
        pending = leaves.observe_pending(include_calc=True, obs_version=reference.v)
        assert pending["n"] == 2
        obs, rows = roots[2]
        expected = [observed(obs, rows[s]) for s in (seat, 1 - seat)]
        for field in expected[0]:
            assert pending[field] == b"".join(
                data[field].tobytes() for data in expected
            )
