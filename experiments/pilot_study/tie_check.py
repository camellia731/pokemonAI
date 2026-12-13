"""Break first-stage ties by testing only the proposed plans on the actual roster."""

import argparse

from pokezero.cycle_runner import freeze, hashes, read
from pokezero.lineup_search import LineupSearch
from pokezero.team_search import _audit, _map_orders, combine
from pokezero.teams import FormatHelper

from . import selection
from .run import FILES
from .search_trial import DEST


def main(i):
    d = read(DEST / f"verified{i}.json")
    if any(d["hashes"][k] != v for k, v in hashes(FILES).items()):
        raise ValueError("Invalid experiment inputs")
    selection.init()
    helper = FormatHelper(read(FILES["format_json"]), dex=selection.dex)
    parent = d["teams"]["parent"]
    starts = next(r for r in d["measurements"] if r["team"] == parent)
    # Parent expansion is independent of the proposals. Use no donor-specific columns.
    rows, cols = [starts["searches"][-1][k] for k in ("rows", "cols")]
    candidates = [(parent, rows)]
    assert len({p["advantage"] for p in d["proposals"]}) == 1
    for p in d["proposals"]:
        packed, mapped, _ = combine(
            helper, parent, d["protected"], d["initial"]["rows"], p["team"], p["order"]
        )
        compatible = list(_map_orders(parent, rows, packed))
        candidates.append((packed, list(dict.fromkeys(compatible + [mapped[1]]))))
    assert candidates[1][0] == d["teams"]["merged"]
    games = [
        LineupSearch(selection.dex, selection.pilot, t, d["opponent"])
        for t, _ in candidates
    ]
    seed = 892000 + i * 100
    fits = [
        g.measure(r, cols, seed=seed, pairs=2)
        for g, (_, r) in zip(games, candidates, strict=True)
    ]
    choice = max(range(1, len(fits)), key=lambda j: fits[j]["value"])
    budget = sum(g.games for g in games)
    audits = [
        _audit(g, fit, cols, seed + 2, 8) for g, fit in zip(games, fits, strict=True)
    ]
    if any(g.unfinished for g in games):
        raise ValueError("Unfinished games")
    report = {
        "choice": choice,
        "fit_games": budget,
        "fits": fits,
        "audits": audits,
        "measurements": [g.record() for g in games],
    }
    freeze(DEST / f"ties{i}.json", report)
    print(
        i,
        choice,
        budget,
        sum(g.games for g in games),
        [f["value"] for f in fits],
        [a["worst"] for a in audits],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=int, choices=[0, 1])
    main(parser.parse_args().case)
