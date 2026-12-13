"""Independent CPU trial from free preview; both sides use the same frozen Raw pilot."""

import json
import os
from collections import Counter
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["RAYON_NUM_THREADS"] = "2"

import torch

from pokezero.cycle_candidates import _sets
from review import innovation_candidates as candidates
from review import partner_probe as pp

OUT = Path("review/innovation_free.json")
SEEDS = range(78000, 78032)


def trial(pilot, team):
    cases = []
    for seed in SEEDS:
        cases.extend([(team, pp.cp.FOE, seed), (pp.cp.FOE, team, seed)])
    games = []
    for i, (winner, left, right) in enumerate(pp.preview_batch(pilot, cases)):
        side = "p1" if i % 2 == 0 else "p2"
        mine, foe = (left, right) if side == "p1" else (right, left)
        score = 0.5 if winner is None else float(side == winner)
        games.append([cases[i][2], side, mine, foe, score])
    return {
        "slots": [s[0] for s in _sets(team)],
        "lineups": dict(Counter(r[2] + "/" + r[3] for r in games)),
        "points": sum(r[4] for r in games),
        "draws": sum(r[4] == 0.5 for r in games),
        "games": games,
    }


def check_pair(e):
    history = json.loads(candidates.HISTORY.read_bytes())
    squads = [set(_sets(t)) for t in history["pool"] + history["history"]]
    bank = set.union(*squads)
    assert len(bank) == 3321
    new = [_sets(e["packed"])[k - 1] for k in e["changed"]]
    pair = {m[0] for m in new}
    helper = pp.FormatHelper(pp.load_format_json(pp.INPUT / "fmt.json"), dex=pp.DECK)
    base = helper.base_species_key
    return {
        "squads": len(squads),
        "sets": len(bank),
        "forms": sorted(pair),
        "teams_per_form": {
            s: sum(any(m[0] == s for m in t) for t in squads) for s in sorted(pair)
        },
        "teams_with_both_forms": sum(pair <= {m[0] for m in t} for t in squads),
        "teams_with_both_bases": sum(
            set(map(base, pair)) <= {base(m[0]) for m in t} for t in squads
        ),
        "sets_in_bank": [m[0] for m in new if m in bank],
        "move_sets_in_bank": [
            m[0] for m in new if any((m[0], m[3]) == (b[0], b[3]) for b in bank)
        ],
    }


def main():
    torch.set_num_threads(2)
    pilot = pp.Pilot()
    variants = json.loads(candidates.OUT.read_bytes())
    teams = {"parent": pp.proposals()["bellibolt"]}
    for key in ("C08", "D44", "E17"):
        teams[key] = variants[key[0]][int(key[1:])]["packed"]
    report = {
        "fields": ["seed", "our_seat", "our_lineup", "opponent_lineup", "our_points"],
        "opponent": [s[0] for s in _sets(pp.cp.FOE)],
        "E17_bank": check_pair(variants["E"][17]),
        "results": {},
    }
    print(report["E17_bank"])
    for key, team in teams.items():
        row = trial(pilot, team)
        report["results"][key] = row
        print(key, {k: v for k, v in row.items() if k != "games"}, flush=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
