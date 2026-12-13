"""Post-selection, separate seeds. Change one component at a time on the selected teams."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pokezero.cycle_candidates import _legal, _sets
from review.innovation_probe import CAND, OUT, TARGET, game, simulate

RESULT = Path("review/innovation_ablation.json")


def swap(team, other, slot, *fields):
    parts = team.split("]")
    before = parts[slot - 1].split("|")
    new = other.split("]")[slot - 1].split("|")
    for i in fields:
        before[i] = new[i]
    parts[slot - 1] = "|".join(before) if fields else "|".join(new)
    return "]".join(parts)


def no_item(team, slot):
    parts = team.split("]")
    f = parts[slot - 1].split("|")
    assert f[2] == "choicescarf"
    f[2] = ""
    parts[slot - 1] = "|".join(f)
    return "]".join(parts)


def cases():
    q = json.loads(CAND.read_bytes())
    assert json.loads(OUT.read_bytes())["winners"] == {
        "B": "B49",
        "C": "C08",
        "D": "D44",
        "E": "E17",
    }
    parent = game.pp.proposals()["bellibolt"]
    c, d, e = [q[key][i]["packed"] for key, i in zip("CDE", (8, 44, 17), strict=True)]
    assert _sets(c)[5][3] == _sets(parent)[5][3]
    assert swap(e, parent, 1) == q["D"][17]["packed"]
    arms = {
        "parent436": (parent, "436"),
        "C_item_only": (swap(parent, c, 6, 2), "436"),
        "C_points_only": (swap(parent, c, 6, 6), "436"),
        "C_order_only": (swap(parent, c, 6, 4), "436"),
        "C_original_item": (swap(c, parent, 6, 2), "436"),
        "C": (c, "436"),
        "parent435": (parent, "435"),
        "D_empty": (no_item(d, 5), "435"),
        "D": (d, "435"),
        "parent145": (parent, "145"),
        "E_1_only": (swap(e, parent, 5), "145"),
        "E_5_only": (swap(e, parent, 1), "145"),
        "E_empty": (no_item(e, 5), "145"),
        "E": (e, "145"),
    }
    helper = game.pp.FormatHelper(
        game.pp.load_format_json(game.pp.INPUT / "fmt.json"), dex=game.pp.DECK
    )
    for name, (team, r) in arms.items():
        assert _legal(helper, team, _sets(team)), name
    return arms


def run():
    policy = json.loads(OUT.read_bytes())["source"]["y"]
    arms = cases()
    seed = 77000
    pairs = 64
    jobs = [
        ([(key + ":" + col, t, r, col)], seed, pairs)
        for key, (t, r) in arms.items()
        for col in TARGET
    ]
    if not RESULT.exists():
        outcomes = {}
        with ProcessPoolExecutor(max_workers=3, initializer=game.init) as pool:
            for values in pool.map(simulate, jobs):
                outcomes.update(values)
        RESULT.write_text(
            json.dumps(
                {"seed": seed, "pairs": pairs, "arms": arms, "games": outcomes},
                indent=2,
            ),
            encoding="utf8",
        )
    result = json.loads(RESULT.read_bytes())
    assert result["arms"] == {k: list(v) for k, v in arms.items()}
    by_seed = {}
    for k in arms:
        raw = [result["games"][k + ":" + c] for c in TARGET]
        grid = np.array(
            [[game.score(s[i : i + 2]) / 2 for i in range(0, len(s), 2)] for s in raw]
        )
        by_seed[k] = np.array(policy) @ grid
        print(k, grid.mean(axis=1) * 128, round(by_seed[k].mean(), 4))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, pairs, (10000, pairs))
    for spec in [
        ["C_item_only", "parent436"],
        ["C", "C_item_only"],
        ["D", "D_empty"],
        ["E", "E_empty"],
        ["E", "E_1_only"],
        ["E", "E_5_only"],
        ["E", "E_1_only", "E_5_only", "parent145"],
    ]:
        delta = np.array([1, -1, -1, 1][: len(spec)]) @ np.array(
            [by_seed[k] for k in spec]
        )
        print(
            spec, delta.mean(), np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
        )


if __name__ == "__main__":
    run()
