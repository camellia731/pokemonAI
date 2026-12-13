"""Freeze action labels, then replay from free preview on unseen seeds and both seats."""

from itertools import product

from experiments.condition_search.discover import sid

from .mine import update
from .play import play


def intervention(game, case, route, action):
    team = game["team"]
    earlier = next(
        (
            e["at"]
            for key in ("low", "high")
            for e in case[key]["edits"]
            if e["kind"] in ("action", "preview")
        ),
        None,
    )
    script = []
    if earlier is not None:
        script.append(game["steps"][earlier][0])
    for e in case[route]["edits"]:
        team = update(team, e)
        if e["kind"] in ("action", "preview"):
            if e["at"] != earlier:
                raise ValueError("Inconsistent preparation")
            script[0] = e["to"]
    script.append([*game["steps"][case["step"]][0][:3], action])
    return team, script


def trials(lab, pilot, games, cases, seeds, *, confirm=False):
    rows = []
    keys = ["raw", "00", "01", "10", "11"]
    if confirm:
        keys.extend(["new_raw", "only_a", "only_b"])
    for c in cases:
        g = games[c["game"]]
        plans = [(g["team"], [])] + [
            intervention(g, c, k, b) for k, b in product(("low", "high"), c["actions"])
        ]
        if confirm:
            t, script = plans[-1]
            plans.extend([(t, []), (t, script[:-1]), (t, script[-1:])])
        cards = [
            (team, g["foe"], s, seat, script)
            for team, script in plans
            for s, seat in product(seeds, (0, 1))
        ]
        results = []
        for i in range(0, len(cards), 128):
            results.extend(play(lab.dex, pilot, cards[i : i + 128]))
        size = 2 * len(seeds)
        cells = {}
        for i, k in enumerate(keys):
            part = results[i * size : (i + 1) * size]
            script = plans[i][1]
            cells[k] = {
                "script": script,
                "scores": [r["score"] for r in part],
                "accepted": [sum(j in r["matched"] for r in part) for j in range(len(script))],
                "joint": sum(len(r["matched"]) == len(script) for r in part) if script else None,
            }
        scores = {k: sum(v["scores"]) / size for k, v in cells.items() if None not in v["scores"]}
        row = {"case": c, "cells": cells}
        if len(scores) == len(keys):
            row["interaction"] = scores["11"] - scores["10"] - scores["01"] + scores["00"]
            row["gain"] = scores["11"] - max(scores[k] for k in ("00", "01", "10", "raw"))
        print(
            c["game"],
            c["step"],
            c["actions"],
            [round(v * size, 1) for v in scores.values()],
            cells["11"]["joint"],
            flush=True,
        )
        rows.append(row)
    return rows


def diagnose(lab, pilot, games, confirmed, seeds):
    """Exploratory checks only. No case selection, training or changes to confirmation."""
    out = []
    for row in confirmed:
        c = row["case"]
        g = games[c["game"]]
        team, script = intervention(g, c, "high", c["actions"][1])
        plans = {}
        if team != g["team"]:
            plans["original_b"] = (g["team"], g["foe"], script[-1:])
            plans["edited_b"] = (team, g["foe"], script[-1:])
            plans["edited_free"] = (team, g["foe"], [])
        if not row["cells"]["11"]["joint"] and script[0][0] != 0:
            # Find out whether changing just our selection can recover a failed transfer.
            preview = [g["steps"][0][0]]
            for name, s in (("raw", []), ("a", script[:-1]), ("b", script[-1:])):
                plans["preview_" + name] = (team, g["foe"], preview + s)
            for (k, b), key in zip(
                product(("low", "high"), c["actions"]), ["00", "01", "10", "11"], strict=True
            ):
                t, s = intervention(g, c, k, b)
                plans["preview_" + key] = (t, g["foe"], preview + s)
        if c["group"] == "primary" and len(script) == 2:
            # Stress test against other legal abilities of the opposing active at B.
            entry = g["steps"][c["step"]][1]
            for i, mon in enumerate(g["foe"].split("]")):
                if not entry or mon.split("|")[0] != entry[1]:
                    continue
                for ability in lab.skills[sid(mon)]:
                    foe = update(g["foe"], {"kind": "ability", "at": i, "to": ability})
                    if lab.dex.team_problems(foe):
                        continue
                    for name, s in (("free", []), ("a", script[:-1]), ("ab", script)):
                        plans[ability + "_" + name] = (team, foe, s)
        records = {}
        for key, (t, f, s) in plans.items():
            results = play(
                lab.dex, pilot, [(t, f, seed, seat, s) for seed, seat in product(seeds, (0, 1))]
            )
            records[key] = {
                "scores": [r["score"] for r in results],
                "joint": sum(len(r["matched"]) == len(s) for r in results) if s else None,
                "chose_b": sum(any(p == script[-1] for p, _ in r["steps"]) for r in results),
            }
        out.append({"game": c["game"], "group": c["group"], "records": records})
    return out


def retest(lab, pilot, games, confirmed, opponents, seeds):
    """Apply the direct discoveries unchanged, without using the other team's identity."""
    rows = []
    for row in confirmed:
        c = row["case"]
        if c["group"] != "primary":
            continue
        g = games[c["game"]]
        team, script = intervention(g, c, "high", c["actions"][1])
        for foe in opponents:
            cells = {}
            for k, (t, s) in {
                "raw": (g["team"], []),
                "only_a": (team, script[:-1]),
                "both": (team, script),
                "ordered": (team, script),
            }.items():
                batch = [(t, foe, seed, seat, s) for seed, seat in product(seeds, (0, 1))]
                results = play(lab.dex, pilot, batch, ordered=k == "ordered")
                cells[k] = {
                    "scores": [r["score"] for r in results],
                    "accepted": [sum(i in r["matched"] for r in results) for i in range(len(s))],
                }
            rows.append({"game": c["game"], "foe": foe, "cells": cells})
    return rows
