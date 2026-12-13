"""Check the frozen item intervention against the other 18 opposing lineups."""

import json
from pathlib import Path

from review.branch_probe import OUT, Edit, cases, g, replay

PANEL = Path("review/branch_panel.json")


def main():
    g.init()
    entries = cases()
    recipe = json.loads(OUT.read_bytes())["item"]["script"]
    assert len(recipe) == 1
    script = [Edit(*recipe[0])._replace(step=-1, turn=-1)]
    cols = json.loads(Path("review/innovation_results.json").read_bytes())["scores"][
        "A"
    ]
    seeds = range(86300, 86308)

    def test(col, test_seeds):
        row = {}
        for k, arm, steps in [
            ("scarf", "E", ()),
            ("empty", "E_empty", ()),
            ("edit", "E_empty", script),
        ]:
            scores, _, applied = replay(entries[arm], (g.FOE, col), test_seeds, steps)
            row[k] = scores
            if steps:
                row["attempts"] = applied
        print(
            col,
            [g.score(row[k]) for k in ("scarf", "empty", "edit")],
            sum(bool(x) for x in row["attempts"]),
            flush=True,
        )
        return row

    runs = {c: test(c, seeds) for c in cols if c != "625"}
    best = max(runs, key=lambda c: g.score(runs[c]["edit"]) - g.score(runs[c]["empty"]))
    held = range(86400, 86432)
    confirm = {"opponent": best, "seeds": list(held), "results": test(best, held)}
    PANEL.write_text(
        json.dumps(
            {"seeds": list(seeds), "script": script, "runs": runs, "confirm": confirm},
            indent=2,
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
