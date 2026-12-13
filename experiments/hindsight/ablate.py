"""Remove instructions, then isolate the first different decision between matched traces."""

import json
from collections import Counter
from itertools import combinations, product
from pathlib import Path

from experiments.condition_search.discover import Lab, player, read

from .play import play
from .verify import intervention

ROOT = Path(__file__).parent / "results"


def plans(game, case):
    team, commands = intervention(game, case, "high", case["actions"][1])
    choices = {"P": game["steps"][0][0], "B": commands[-1]}
    if len(commands) == 2:
        if commands[0][0] == 0:
            choices["P"] = commands[0]
        else:
            choices["A"] = commands[0]
    if team != game["team"]:
        choices["T"] = None
    for size in range(len(choices) + 1):
        for keys in combinations(sorted(choices), size):
            t = team if "T" in keys else game["team"]
            script = sorted(choices[k] for k in keys if k != "T")
            # Do not score an instruction that requires the very move being removed.
            if any(
                e["kind"] == "move"
                and any(
                    s[1] == game["team"].split("]")[e["at"]].split("|")[0]
                    and s[3].split()[:2] == ["move", e["to"]]
                    for s in script
                )
                for e in case["high"]["edits"]
                if "T" not in keys
            ):
                continue
            yield "".join(keys), (t, script)


def games_for(lab, pilot, g, panel, seeds):
    cards = [
        (t, g["foe"], seed, seat, s)
        for t, s in panel.values()
        for seed, seat in product(seeds, (0, 1))
    ]
    rows = []
    for start in range(0, len(cards), 128):
        rows.extend(play(lab.dex, pilot, cards[start : start + 128]))
    if any(r["score"] is None for r in rows):
        raise RuntimeError("Incomplete paired trial")
    n = 2 * len(seeds)
    return {key: rows[i * n : (i + 1) * n] for i, key in enumerate(panel)}


def summarize(panel, runs):
    return {
        k: {
            "script": panel[k][1],
            "scores": [r["score"] for r in games],
            "accepted": [sum(i in r["matched"] for r in games) for i in range(len(panel[k][1]))],
        }
        for k, games in runs.items()
    }


def minimal(cells):
    """Retain the fewest components without worsening any discovery seat pair."""
    full = max(cells, key=len)

    def pairs(k):
        y = cells[k]["scores"]
        return [a + b for a, b in zip(y[::2], y[1::2], strict=True)]

    keep = [k for k in cells if all(a >= b for a, b in zip(pairs(k), pairs(full), strict=True))]
    return min(keep, key=lambda k: (len(k), -sum(pairs(k)), k))


def first_change(original, edited):
    for i, ((a, b), (c, d)) in enumerate(zip(original["steps"], edited["steps"])):
        if b != d:
            return None
        if a != c:
            if a and c and a[:3] == c[:3]:
                return i, tuple(a), tuple(c)
            return None
    return None


def study(lab, pilot, g, case):
    panel = dict(plans(g, case))
    screen = games_for(lab, pilot, g, panel, range(850000, 850016))
    data = summarize(panel, screen)
    report = {
        "game": case["game"],
        "group": case["group"],
        "screen": data,
        "full": max(data, key=len),
        "minimal": minimal(data),
    }
    # A different roster can cause a change at a turn we never instructed.
    if "T" in panel:
        _, steps = intervention(g, case, "low", case["actions"][1])
        fixed = ([g["steps"][0][0]] if steps[0][0] else []) + steps
        control = {"base": (g["team"], fixed), "edit": (panel["T"][0], fixed)}
        traces = games_for(lab, pilot, g, control, range(850000, 850016))
        counts = Counter(
            first_change(x, y)
            for x, y in zip(traces["base"], traces["edit"], strict=True)
            if all(t["replayable"] and len(t["matched"]) == len(fixed) for t in (x, y))
        )
        report["control"] = summarize(control, traces)
        panel.update(control)
        counts.pop(None, None)
        if counts:
            (index, left, right), count = counts.most_common(1)[0]
            report["branch"] = {"step": index, "left": left, "right": right, "count": count}
            for name, (team, _) in control.items():
                for side, cmd in (("left", left), ("right", right)):
                    panel[name + "_" + side] = (team, sorted(fixed + [list(cmd)]))
            panel["replacement"] = (g["team"], [list(right)])
    report["check"] = summarize(panel, games_for(lab, pilot, g, panel, range(851000, 851064)))
    return report


def main():
    games = read(ROOT / "games.json")
    lab, pilot = Lab(), player()
    rows = []
    for r in read(ROOT / "confirm.json"):
        c = r["case"]
        row = study(lab, pilot, games[c["game"]], c)
        print(
            c["game"],
            c["group"],
            row["minimal"],
            row.get("branch"),
            {k: sum(v["scores"]) for k, v in row["check"].items()},
            flush=True,
        )
        rows.append(row)
    (ROOT / "ablate.json").write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
