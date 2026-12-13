"""Opening observations, score interventions and bench controls. No games to completion."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from review.bench_probe import g, observe, rosters

FILE = Path("review/bench_input.json")


def first(teams, seed):
    n = len(teams)
    b = g.ninjask.Batch(g.pp.DECK, n)
    b.turn_limit = 120
    b.reset_many_with_preview(
        list(range(n)),
        teams,
        [g.FOE] * n,
        [seed] * n,
        [g.ids["145"]] * n,
        [g.ids["625"]] * n,
    )
    obs = observe(b)
    assert obs["who"].tolist() == [[k, s] for k in range(n) for s in (0, 1)]
    for i in range(n):
        assert b.battle(i).legal_choices("p2") == [
            "move 1",
            "move 2",
            "move 3",
            "move 4",
            "switch 2",
            "switch 3",
        ]
        assert b.battle(i).legal_choices("p1")[1] == "move 1 mega"
    return b, obs


def diff(obs, i, j):
    delta = {}
    for k in ["ids", "mon_feat", "global_feat", "action_meta", "action_calc"]:
        v = obs[k]
        if k.startswith("action"):
            v = [v[a:b] for a, b in zip(obs["offsets"], obs["offsets"][1:])]
        delta[k] = np.argwhere(v[i] != v[j]).tolist()
    return delta


def public_test(tox, gar):
    # Keep the opposing preview constant in the last two arms.
    def hidden_edit(team):
        p = team.split("]")
        member = p[1].split("|")
        member[2] = ""
        member[4] = ",".join(reversed(member[4].split(",")))
        member[5] = "Serious"
        p[1] = "|".join(member)
        edited = "]".join(p)
        assert not g.pp.DECK.team_problems(edited)
        return edited

    _, q = first([tox, gar, hidden_edit(tox), hidden_edit(gar)], 81000)
    obs = {
        "our_diff": diff(q, 0, 2),
        "opponent_diff": diff(q, 1, 3),
        "hidden_tox": diff(q, 1, 5),
        "hidden_gar": diff(q, 3, 7),
    }
    for k in ("our_diff", "hidden_tox", "hidden_gar"):
        assert not any(obs[k].values())
    assert all(c == 26 for _, c in obs["opponent_diff"]["action_calc"])
    scores = {}
    for label, swap in (("normal", False), ("exchange_calc", True)):
        data = dict(q)
        if swap:
            data["action_calc"] = q["action_calc"].copy()
            for i, j in [(1, 3), (3, 1)]:
                a, c = q["offsets"][i : i + 2]
                k, l = q["offsets"][j : j + 2]
                data["action_calc"][a:c, 26] = q["action_calc"][k:l, 26]
        logits = g.pilot.forward(data)[0]
        scores[label] = {}
        for i, name in [(1, "tox"), (3, "gar")]:
            a, c = q["offsets"][i : i + 2]
            values = logits[a:c].astype(float)
            p = np.exp(values - values.max())
            scores[label][name] = {
                "logits": values.tolist(),
                "softmax": (p / p.sum()).tolist(),
                "flip_minus_wave": float(values[3] - values[2]),
            }
    return {**obs, "scores": scores}


def survey(tox, gar):
    helper = g.pp.FormatHelper(
        g.pp.load_format_json(g.pp.INPUT / "fmt.json"), dex=g.pp.DECK
    )
    candidates = {"toxapex": tox, "garchomp": gar}
    for form, t in g.pp.proposals().items():
        slots = tox.split("]")
        slots[1] = t.split("]")[2]
        team = "]".join(slots)
        if g.pp._legal(helper, team, g.pp._sets(team)):
            candidates.setdefault(form, team)
    forms = list(candidates)
    out = {k: {"pivots": [], "partner": candidates[k].split("]")[1]} for k in forms}
    seeds = range(82000, 82008)
    for seed in seeds:
        b, obs = first(list(candidates.values()), seed)
        logits = g.pilot.forward(obs)[0]
        picks = []
        for r, (k, side) in enumerate(obs["who"].tolist()):
            a, c = obs["offsets"][r : r + 2]
            if side == 1:
                act = 1 + int(logits[a:c].argmax())
                assert out[forms[k]].setdefault("opening", act) == act
            else:
                assert int(logits[a:c].argmax()) == 1
            picks.append(3 if side else 1)
        assert not any(b.step(picks))
        q = observe(b)
        logits = g.pilot.forward(q)[0]
        assert q["who"].tolist() == [[k, 1] for k in range(len(forms))]
        for k, form in enumerate(forms):
            assert b.battle(k).legal_choices("p2") == ["switch 2", "switch 3"]
            a, c = q["offsets"][k : k + 2]
            out[form]["pivots"].append(int(logits[a:c].argmax()) + 2)
    return out


def main():
    g.init()
    t = rosters()
    tox, gar = t["tox"][0], t["gar"][0]
    report = public_test(tox, gar)
    print(report, flush=True)
    data = survey(tox, gar)
    print(
        "forms",
        len(data),
        "opening/pivot2 count",
        Counter((r["opening"], r["pivots"].count(2)) for r in data.values()),
    )
    print("examples", data["toxapex"], data["garchomp"])
    report["forms"] = data
    FILE.write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
