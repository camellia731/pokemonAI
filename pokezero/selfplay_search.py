"""Score 6-pick-3 self-play and collect both players' Search targets in the same games."""

from pokezero.cycle_matches import TURN_LIMIT
from pokezero.scheduled_player import collect


def search_pairs(files, cards, *, seed, device, workers):
    """Return (scores in first-team perspective, SearchDistillBuffer, collection stats).

    As in selfplay_cup.play_pairs, each card plays once in each seat with the
    same battle seed. Use the evaluation action temperature, while keeping the
    usual soft distillation targets for both players.
    """
    fixtures = []
    for a, b, battle_seed in cards:
        if a.count("]") != 5 or b.count("]") != 5:
            raise ValueError("Search cups require six-member teams")
        fixtures.extend(((a, b, battle_seed), (b, a, battle_seed)))
    if not fixtures or workers < 1:
        raise ValueError("Search needs cards and a positive worker count")
    buf, stats = collect(files, fixtures, seed=seed, device=device, workers=workers, play_temp=0.0)
    if stats["intact_games"] != len(fixtures) or stats["total_steps"] != buf.size:
        raise RuntimeError("Incomplete self-play trajectories")

    line = []
    for i, ((_, _, s), row) in enumerate(zip(fixtures, stats["scheduled_results"], strict=True)):
        winner = row["winner_side"]
        if row["seed"] != s or winner not in (None, "p1", "p2"):
            raise RuntimeError("Unexpected battle seed or winner")
        if not row["completed"]:
            if winner is not None or row["turns"] < TURN_LIMIT:
                raise RuntimeError("Unexpected Search cutoff")
            line.append("X")
        elif winner is None:
            line.append("D")
        else:
            line.append("W" if winner == ("p1", "p2")[i % 2] else "L")
    return "".join(line), buf, stats
