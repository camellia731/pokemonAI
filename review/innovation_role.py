"""Change the third member of E17. Inspect local transfer to other legal scarf users."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pokezero.cycle_candidates import _legal, _sets
from review.innovation_ablation import cases, swap
from review.innovation_probe import OUT, game, measure

FILE = Path("review/innovation_role.json")


def main():
    a = cases()
    e = a["E"][0]
    tests = {"frost": (e, "145"), "latias": (swap(e, a["D"][0], 5), "145")}
    for k in ["C", "C_item_only"]:
        tests[k] = (swap(a[k][0], e, 1), "146")
    pp = game.pp
    helper = pp.FormatHelper(pp.load_format_json(pp.INPUT / "fmt.json"), dex=pp.DECK)
    for name in ["wash", "heat", "fan", "mow"]:
        t = e.replace("rotomfrost|", "rotom" + name + "|")
        if _legal(helper, t, _sets(t)):
            tests[name] = (t, "145")
    for team, row in tests.values():
        sets = _sets(team)
        assert _legal(helper, team, sets)
        assert sets[0] == _sets(e)[0] and sets[3] == _sets(e)[3]
        last = sets[int(row[-1]) - 1]
        assert last[1] == "choicescarf" and "thunderbolt" in last[3]
    data = json.loads(FILE.read_bytes()) if FILE.exists() else {}
    assert data.setdefault("teams", {k: list(v) for k, v in tests.items()}) == {
        k: list(v) for k, v in tests.items()
    }
    with ProcessPoolExecutor(max_workers=4, initializer=game.init) as pool:
        table = measure(
            pool, data, "role", tests, ["156", "625", "412", "425"], 79300, 32, FILE
        )
    p = np.array(json.loads(OUT.read_bytes())["source"]["y"])
    print(list(tests), table * 64, table[:, :2] @ p)


if __name__ == "__main__":
    main()
