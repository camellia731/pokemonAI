"""Locked four-proposal shortlists, then fresh six-world games with both previews free."""

from collections import defaultdict

from pokezero.cycle_decision import _sign_flip, validate
from pokezero.cycle_matches import battle
from pokezero.cycle_runner import files_at, freeze, hashes
from pokezero.cycle_schedule import spec

from .discover import INPUT, OUT, Lab, read
from .verify import panel


def choose(row, shortlist):
    # Only four active-ability scores are visible here. No exhaustive control oracle.
    return max(shortlist, key=lambda p: row[p[0]]["values"][1][row[p[0]]["moves"].index(p[1])])


def schedule(lab):
    data = read(OUT / "interaction_fit.json")["trials"]
    screens = defaultdict(dict)
    for i in range(4):
        for r in read(OUT / f"receiver{i}.json"):
            screens[r["actor"]][r["sources"][0][0]] = r
    foes = panel(lab, final=True)
    cards, teams, mapping = [], {}, []
    seen = {}
    for trial in data:
        actor = trial["actor"]
        i = list(screens).index(actor)
        foe = f"f{i}"
        teams[foe] = foes[i]
        lead, move = choose(screens[actor], trial["top4"])
        active = screens[actor][lead]["sources"][0][2]
        t = lab.team(lead, active, actor, move)
        if not t:
            raise ValueError("Invalid team")
        if (t, foe) not in seen:
            key = f"c{len(cards)}"
            seen[t, foe] = len(cards)
            teams[key] = t
            cards.append([key, foe, 930000 + i])
        mapping.append(
            {
                "id": seen[t, foe],
                "method": trial["method"],
                "actor": actor,
                "lead": lead,
                "move": move,
            }
        )
    return {"mapping": mapping, "request": spec("drafter", hashes(files_at(INPUT)), teams, cards)}


def report(plan, games):
    totals = validate(plan["request"], games)
    stats = {}
    paired = defaultdict(dict)
    for row in plan["mapping"]:
        g = games[row["id"]]
        paired[row["actor"]][row["method"]] = totals[row["id"]]
        s = stats.setdefault(
            row["method"], {"points": 0, "games": 0, "both": 0, "actor": 0, "unfinished": 0}
        )
        for slots, pt, done in zip(g["brought"][0], g["scores"], g["completed"], strict=True):
            s["points"] += pt
            s["games"] += 1
            s["actor"] += int(1 in slots)
            s["both"] += int(0 in slots and 1 in slots)
            s["unfinished"] += int(not done)
    for k, entry in stats.items():
        if k == "learned":
            continue
        diffs = [r["learned"] - r[k] for r in paired.values()]
        entry["learned_vs_method"] = {
            "better": sum(d > 0 for d in diffs),
            "worse": sum(d < 0 for d in diffs),
            "same": diffs.count(0),
            "one_sided_p": _sign_flip(diffs),
        }
    return stats


if __name__ == "__main__":
    plan = schedule(Lab())
    freeze(OUT / "interaction_plan.json", plan)
    dest = OUT / "interaction_games.json"
    if not dest.exists():
        results = battle(files_at(INPUT), plan["request"], device="cpu", workers=4)
        freeze(dest, results)
    summary = report(plan, read(dest))
    freeze(OUT / "interaction_summary.json", summary)
    print(summary)
