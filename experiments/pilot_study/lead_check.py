"""Single-case follow-up. Freeze both rosters and the Raw opponent's response."""

import torch

import ninjask
from pokezero.cycle_candidates import _sets

from .lineups import lineups
from .run import FILES, OUT, freeze, hashes, load, play, read


@torch.inference_mode()
def main():
    plan = read(OUT / "design.json")
    assert hashes(FILES) == plan["inputs"]
    dex = ninjask.Dex.load(str(FILES["format_json"]))
    pilot = load(FILES["player"])
    case = plan["train"][0]
    team = case["team"]
    assert [m[0] for m in _sets(team)] == [
        "basculegion",
        "golisopod",
        "garchomp",
        "goodrahisui",
        "metagross",
        "kommoo",
    ]
    foes = plan["panels"][0]
    cards = [(team, f, 290000 + i) for i, f in enumerate(foes)]
    # Opponent picks at simultaneous preview, before seeing our choice.
    actions = lineups(dex, pilot, cards)["raw"]
    reply = [j for _, j in actions]
    orders = ninjask.Battle(dex, *cards[0]).legal_choices("p1")
    assert all(orders[i] == "team 124" for i, _ in actions[:2])
    rows = {}
    for lineup in ("124", "624", "214", "246", "412", "426", "324", "524"):
        idx = orders.index("team " + lineup)
        games = []
        for i, f in enumerate(foes):
            # More seeds against the two original opponents. The other 38
            # opponents had not faced this roster in the original comparison.
            for k in range(16 if i < 2 else 2):
                seed = 291000 + 16 * i + k
                games.extend(
                    [(team, f, seed, idx, reply[i]), (f, team, seed, reply[i], idx)]
                )
        result = "".join(
            play(dex, games[s : s + 128], pilot)[0] for s in range(0, len(games), 128)
        )
        assert "X" not in result
        rows[lineup] = result
        print(
            lineup,
            [
                (s.count("W"), s.count("D"), len(s))
                for s in (result[:32], result[32:64], result[64:])
            ],
            flush=True,
        )
    freeze(OUT / "lead_check.json", {"opponent_choices": reply, "scores": rows})


if __name__ == "__main__":
    main()
