from itertools import combinations

import ninjask
from experiments.cycle_live.direct_panel import FORMAT, PHASE, build, donors, roster
from pokezero.cycle_checks import _validate_panel
from pokezero.cycle_runner import read
from pokezero.direct_selection import schedule
from pokezero.teams import FormatHelper


def test_fresh_validation_pairs(tmp_path):
    helper = FormatHelper(read(FORMAT), dex=ninjask.Dex.load(str(FORMAT)))

    def key(t):
        return tuple(sorted(map(helper.base_species_key, roster(t))))

    seed = 74528
    panel = build(tmp_path, seed)
    assert not list(tmp_path.iterdir())
    assert panel == build(tmp_path, seed)
    assert len(set(map(key, panel))) == len(panel) == 80
    old = [t for p in PHASE.glob("*/runs/*/inputs/panel.json") for t in read(p)]
    assert set(map(key, panel)).isdisjoint(map(key, old))
    rows = [set(donors([t])) for t in panel]
    assert all(not a & b for a, b in zip(rows[::2], rows[1::2], strict=True))
    assert all(len(a & b) <= 1 for a, b in combinations(rows, 2))

    # Exclude even a newly proposed team whose components would otherwise be eligible.
    plan = {"pool": panel[:1], "history": []}
    fresh = build(tmp_path, seed, plan=plan)
    _validate_panel(fresh, plan, FORMAT)
    assert set(donors(fresh)).isdisjoint(donors(panel[:1]))
    plan.update(
        targets={"league0": "a", "league1": "b"},
        p=[0.4, 0.6],
        picks={"exploit": [0, 1], "explore": [2, 3]},
    )
    budget = {
        "seed": seed,
        "screen_pairs": 1,
        "selection_pairs": 1,
        "confirm_pairs": 1,
        "payoff_pairs": 1,
        "player_pairs": 4,
    }
    assert 2 * len(schedule(plan, budget, fresh)["player"]) == 320
