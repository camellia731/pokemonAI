"""Report reproducible improvements; never label an unresolved comparison a tie."""

from experiments.condition_search.discover import read
from pokezero.cycle_candidates import _sets
from pokezero.cycle_decision import _sign_flip

from .prepare import OUT, save


def holm(raw):
    adjusted = {}
    running = 0.0
    for i, k in enumerate(sorted(raw, key=raw.get)):
        running = max(running, (len(raw) - i) * raw[k])
        adjusted[k] = min(1.0, running)
    return adjusted


def tail(x, y):
    if len(x) != len(y) or not x or len(x) % 2:
        raise ValueError("Need complete seat pairs")
    return _sign_flip([x[i] + x[i + 1] - y[i] - y[i + 1] for i in range(0, len(x), 2)])


def controls(key, cells):
    # Test all simpler subplans. Demand that any T label also beats every
    # unmodified-team solution we tried, including a transplanted decision.
    return [k for k in cells if set(k) < set(key) or ("T" in key and "T" not in k)]


def classify(panel, reports, alpha=0.05):
    p, component = {}, {}
    for r in reports:
        cells = r["check"]
        for k, x in cells.items():
            if not k:
                continue
            i = r["id"], k
            p[i] = tail(x["scores"], cells[""]["scores"])
            component[i] = max(
                tail(x["scores"], cells[ref]["scores"]) for ref in controls(k, cells)
            )
    screen = holm(p)
    support = holm(component)
    out = []
    for r in reports:
        i, cells = r["id"], r["check"]
        totals = {k: sum(x["scores"]) for k, x in cells.items()}
        row = panel[i]
        old, new = map(_sets, (row["team"], row["variants"][r["picks"]["T"]]))
        (slot,) = [j for j in range(6) if old[j] != new[j]]
        labels = []
        for k, v in cells.items():
            if not k or not v["joint"] or support[i, k] > alpha or screen[i, k] > alpha:
                continue
            if k == "C":
                labels.append("P" if r["copy"]["after"][0] == 0 else "A")
            else:
                labels.append(k)
        copy = r["copy"]
        after = copy["after"] if copy else None
        out.append(
            {
                "id": i,
                "best": r["best"],
                "wins": totals,
                "raw_p_adj": {k: screen[i, k] for k in cells if k},
                "component_p_adj": {k: support[i, k] for k in cells if k},
                "routes": sorted(set(labels)),
                "confirmed_preselection": bool(r["best"] and screen[i, r["best"]] <= alpha),
                "slot": slot + 1,
                "species": old[slot][0],
                "copy": copy["condition"] if copy else None,
                "changed_preview": bool(after and after[0] == 0),
                "new_slot_selected": str(slot + 1) in after[3].split()[1]
                if after and after[0] == 0
                else None,
                "same_results_as_copy": cells["T"]["scores"] == cells[copy["condition"]]["scores"]
                if copy
                else None,
            }
        )
    return out


if __name__ == "__main__":
    panel = read(OUT / "panel.json")
    reports = [read(OUT / f"paired{i:02}.json") for i in range(len(panel))]
    rows = classify(panel, reports)
    save("summary", rows)
    for row in rows:
        print(row["id"], row["best"], row["routes"], row["wins"])
