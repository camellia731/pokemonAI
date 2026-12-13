"""Free 6-world evaluation. Roster and Search seeds stay paired across variants."""

from pokezero.cycle_runner import read

ARMS = ("original", "moves", "body", "full", "direct")


def schedule(out, arm):
    p = read(out / "plan.json")
    if arm not in ARMS:
        raise ValueError("Unknown trial")
    teams, ids, cards = {}, {}, []

    def add(team):
        if team not in ids:
            ids[team] = f"t{len(teams)}"
            teams[ids[team]] = team
        return ids[team]

    for i, team in enumerate(p["original"]):
        if arm == "original":
            entrant = team
        else:
            row = read(out / "edits" / f"{i:03d}.json")
            if row["original"] != team:
                raise ValueError("Wrong parent")
            entrant = row["full" if arm == "direct" else arm]
        for j in range(p["checks"]):
            ix = i * p["checks"] + j
            if arm == "direct":
                foe, seed = team, p["direct_seeds"][ix]
            else:
                foe, seed = p["held"][ix], p["test_seeds"][ix]
            cards.append([add(entrant), add(foe), seed])
    return {
        "phase": arm,
        "worlds": 6,
        "teams": teams,
        "cards": cards,
        "hashes": {k: v for k, v in p["hashes"].items() if k != "drafter"},
    }
