"""Follow-up diagnostic. Can we keep 345, 346 and the new 145 in one legal roster?"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import review.innovation_probe as live
from pokezero.cycle_candidates import _legal, _sets

RESULT = Path("review/innovation_pack.json")


def main():
    base = json.loads(live.OUT.read_bytes())
    cols = list(base["scores"]["A"])
    assert cols[:15] == live.PANEL
    pp = live.game.pp
    parent = pp.proposals()["bellibolt"]
    candidates = json.loads(live.CAND.read_bytes())
    e = candidates["E"][17]["packed"]
    parts = parent.split("]")
    parts[:2] = [e.split("]")[k] for k in [0, 4]]
    combined = "]".join(parts)
    fmt = pp.FormatHelper(pp.load_format_json(pp.INPUT / "fmt.json"), dex=pp.DECK)
    assert _legal(fmt, combined, _sets(combined))
    rows = [r for r in live.ORDERS if set(r) in (set("345"), set("346"), set("124"))]
    assert len(rows) == 9
    # This standalone replay uses the same measurement helper with a separate output.
    data = json.loads(RESULT.read_bytes()) if RESULT.exists() else {}
    assert data.setdefault("packed", combined) == combined
    rec = {r: (combined, r) for r in rows}
    with ProcessPoolExecutor(max_workers=4, initializer=live.game.init) as pool:
        a = live.measure(pool, data, "train", rec, cols, 79000, 8, RESULT)
        strategies = {}
        for label, idx in (
            ("old_only", [i for i, r in enumerate(rows) if "1" not in r]),
            ("with_pair", list(range(9))),
        ):
            x, v = live.game.strategy(a[idx])
            p = {rows[j]: float(w) for w, j in zip(x, idx, strict=True) if w > 1e-8}
            strategies[label] = {"mix": p, "fit": v}
            print(label, v, p, flush=True)
        data["policy"] = strategies
        live.save(data, RESULT)
        b = live.measure(pool, data, "test", rec, cols, 79100, 16, RESULT)
        for label, s in strategies.items():
            y = np.array([s["mix"].get(r, 0) for r in rows]) @ b
            s["scores"] = dict(zip(cols, y.tolist(), strict=True))
            print(label, y.min(), cols[y.argmin()], flush=True)
        # Retest the proposed trio in the exact E roster as well, including the free opposing preview.
        bare = {"E145": (e, "145"), "E416": (e, "416"), "E346": (e, "346")}
        targets = ["156", "625", "214", "412", "425", "512"]
        m = live.measure(pool, data, "direct", bare, targets, 79200, 32, RESULT)
        print(targets, m * 64, flush=True)
        live.save(data, RESULT)


if __name__ == "__main__":
    main()
