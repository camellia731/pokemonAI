"""Freeze one positive nomination per public condition and check terminal results."""

import json
from pathlib import Path

import numpy as np

import ninjask
from pokezero.model import observe_batch, unpack_rich_obs

from .discover import OUT, Lab, player, read, sid


def nominations(rows):
    picked = {}
    for r in rows:
        key = json.dumps(r["state"], sort_keys=True)
        if r["gain"] > 0 and (key not in picked or r["gain"] > picked[key]["gain"]):
            picked[key] = r
    return list(picked.values())


def panel(lab, *, final=False):
    def key(t):
        return tuple(sorted(lab.helper.base_species_key(sid(m)) for m in t.split("]")))

    seen = {key(t) for t in lab.foes}
    result = []
    for name in ("next/panel.json", "003/panel.json", "panel.json"):
        for t in read(Path("experiments/cycle_live/inputs") / name):
            if key(t) in seen:
                continue
            seen.add(key(t))
            if final == (name != "next/panel.json"):
                result.append(t)
    return result


def instruction(b, side, team):
    req = json.loads(b.request(side))
    if req.get("forceSwitch") or not req.get("active"):
        return None
    if b.turn == 1:
        return "switch 2"
    name = team.split("]")[1].split("|")[0]
    actor = req["side"]["pokemon"][0]["ident"].split(": ", 1)[-1]
    if (
        actor == name
        and req["active"][0]["moves"][0]["id"] == team.split("]")[1].split("|")[4].split(",")[0]
    ):
        return "move 1"
    return None


def play(lab, pilot, team, foes, turns, seed=581000):
    cards = [
        (*((f, team) if seat else (team, f)), seed + i, 0, 0)
        for i, f in enumerate(foes)
        for seat in (0, 1)
    ]
    batch = ninjask.Batch(lab.dex, len(cards))
    batch.turn_limit = 120
    batch.reset_many_with_preview(list(range(len(cards))), *map(list, zip(*cards, strict=True)))
    denied = {}
    sent = [set() for _ in cards]
    while not all(batch.dones()):
        obs = unpack_rich_obs(observe_batch(batch, True, pilot.v), pilot.v)
        if not obs["n"]:
            raise RuntimeError("Missing choice")
        logits = pilot.forward(obs)[0]
        rows = list(map(tuple, obs["who"].tolist()))
        picks = []
        matched = {}
        for i, (g, s) in enumerate(rows):
            a, b = obs["offsets"][i : i + 2]
            scores = logits[a:b]
            for j in denied.get((g, s), ()):
                if j < len(scores):
                    scores[j] = -np.inf
            if not np.isfinite(scores).any():
                raise RuntimeError("No legal choice")
            pick = int(scores.argmax())
            turn = batch.turn(g)
            if s == g % 2 and turn in (1, 2) and turn not in sent[g]:
                battle = batch.battle(g)
                side = f"p{s + 1}"
                cmd = instruction(battle, side, team)
                legal = battle.legal_choices(side)
                if cmd in legal and np.isfinite(scores[legal.index(cmd)]):
                    if turn in turns:
                        pick = legal.index(cmd)
                    if pick == legal.index(cmd):
                        matched[g, s] = turn
            picks.append(pick)
        for key, flag, pick in zip(rows, batch.step(picks), picks, strict=True):
            if flag & 1:
                denied.setdefault(key, set()).add(pick)
            else:
                denied.pop(key, None)
                if key in matched:
                    sent[key[0]].add(matched[key])
    results = []
    for i in range(len(cards)):
        w = batch.winner(i)
        if w is None and not batch.battle(i).ended:
            raise RuntimeError("Unresolved battle")
        results.append(0.5 if w is None else int(w == f"p{i % 2 + 1}"))
    return {
        "results": results,
        "first": sum(1 in s for s in sent),
        "second": sum(2 in s for s in sent),
        "both": sum(len(s) == 2 for s in sent),
    }


def verify(lab, pilot, foes, r, source, *, final=False):
    lead, neutral, active = source
    moves = [r["control"], r["move"]]
    if final:
        moves.append(lab.raw[r["actor"]].split("|")[4].split(",")[0])
    teams = {
        f"{a}{b}": lab.team(lead, ability, r["actor"], move)
        for a, ability in enumerate((neutral, active))
        for b, move in enumerate(moves)
    }
    if not all(teams.values()):
        raise ValueError("Illegal candidate")
    seed = 582000 if final else 581000
    trials = {k: play(lab, pilot, t, foes, (1, 2), seed) for k, t in teams.items()}
    for k in teams if final else ("00", "11"):
        trials["raw" + k] = play(lab, pilot, teams[k], foes, (), seed)
    if final:
        for turn in (1, 2):
            trials[f"only{turn}"] = play(lab, pilot, teams["11"], foes, (turn,), seed)
    for k, v in trials.items():
        if not final or k not in ("11", "raw11", "only1", "only2"):
            trials[k] = {"results": v["results"]}
    print(
        lead,
        r["actor"],
        r["move"],
        {k: sum(v["results"]) for k, v in trials.items()},
        flush=True,
    )
    return {
        "source": source,
        "actor": r["actor"],
        "control": r["control"],
        "move": r["move"],
        "gain": r["gain"],
        "teams": teams,
        "trials": trials,
    }


def confirm(lab, pilot, rows):
    foes = panel(lab, final=True)
    top = max(rows, key=lambda r: r["gain"])
    report = {"foes": foes, "cases": []}
    for source in top["sources"][:2]:
        report["cases"].append(verify(lab, pilot, foes, top, source, final=True))
    (OUT / "confirm.json").write_text(json.dumps(report), encoding="utf-8")


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("--confirm", action="store_true")
    lab = Lab()
    pilot = player()
    foes = panel(lab)
    rows = nominations(read(OUT / "screen.json"))
    if not rows:
        raise SystemExit("No positive nominations for this screen.")
    if cli.parse_args().confirm:
        confirm(lab, pilot, rows)
        raise SystemExit
    print(len(foes), "opponents", len(rows), "nominations", flush=True)
    report = {"foes": foes, "primary": [], "transfer": []}
    for group, idx in [("primary", 0), ("transfer", 1)]:
        for r in rows:
            if len(r["sources"]) <= idx:
                continue
            report[group].append(verify(lab, pilot, foes, r, r["sources"][idx]))
    (OUT / "games.json").write_text(json.dumps(report), encoding="utf-8")
