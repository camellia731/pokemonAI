"""Hold the opponent preview and Raw play fixed while varying our selection."""

import numpy as np
import torch

import ninjask
from pokezero.model import observe_batch, unpack_rich_obs
from pokezero.teams import FormatHelper

from .preview_check import origins
from .run import FILES, OUT, freeze, hashes, load, pairs, play, read


def lineups(dex, pilot, cards, tags=None):
    """Choose both sides independently. Only constrain the team's own orders."""
    batch = ninjask.Batch(dex, len(cards))
    batch.reset_many(list(range(len(cards))), *map(list, zip(*cards, strict=True)))
    obs = unpack_rich_obs(observe_batch(batch, True, pilot.v), pilot.v)
    scores, _ = pilot.forward(obs)
    picks = {"raw": {}}
    if tags is not None:
        picks.update(anchor={}, trio={})
    for j, (i, side) in enumerate(obs["who"].tolist()):
        a, b = obs["offsets"][j : j + 2]
        z = scores[a:b]
        slots = obs["action_meta"][a:b, 1:4]
        assert len(slots) == 60 and obs["preview"][j]
        best = int(z.argmax())
        for rows in picks.values():
            rows[i, side] = best
        if tags is None or side != i % 2:
            continue
        tag = tags[i // 4]
        masks = {
            "anchor": (slots == tag["anchor"]).any(1),
            "trio": np.isin(slots, tag["changed"]).all(1),
        }
        assert masks["anchor"].sum() == 30 and masks["trio"].sum() == 3
        for name, mask in masks.items():
            picks[name][i, side] = int(np.where(mask, z, -np.inf).argmax())
    return {
        k: [(p[i, 0], p[i, 1]) for i in range(len(cards))] for k, p in picks.items()
    }


@torch.inference_mode()
def main():
    plan = read(OUT / "design.json")
    assert hashes(FILES) == plan["inputs"]
    pilot = load(FILES["player"])
    dex = ninjask.Dex.load(str(FILES["format_json"]))
    helper = FormatHelper(read(FILES["format_json"]), dex=dex)
    tags = [origins(r, helper) for r in plan["train"]]
    cards = pairs([r["team"] for r in plan["train"]], plan["panels"][0], 2, 108000)
    choices = lineups(dex, pilot, cards, tags)

    def run(name, start):
        fixed = [
            (a, b, start + i // 2, *choices[name][i])
            for i, (a, b, _) in enumerate(cards)
        ]
        scores = play(dex, fixed, pilot)[0]
        assert "X" not in scores
        return scores

    assert run("raw", 108000) == read(OUT / "branches.json")["child"]
    starts = [280000 + j * (len(cards) // 2) for j in range(4)]
    scores = {}
    for name in choices:
        scores[name] = [run(name, s) for s in starts]
        games = "".join(scores[name])
        print(name, games.count("W"), games.count("D"), len(games), flush=True)
    freeze(OUT / "lineups.json", {"starts": starts, "scores": scores})

    # One Search choice per matchup, replayed from both seats. The opponent
    # and every turn after preview use exactly the same pilot as above.
    preview = read(OUT / "preview_check.json")["rows"]
    assert len(preview) * 2 == len(cards)
    orders = ninjask.Battle(dex, *cards[0]).legal_choices("p1")
    choices["search"] = []
    for i, row in enumerate(preview):
        assert row["game"] // 2 == i
        cmd = "team " + "".join(str(s + 1) for s in row["search"])
        idx = orders.index(cmd)
        for seat in (0, 1):
            pair = list(choices["raw"][2 * i + seat])
            pair[seat] = idx
            choices["search"].append(pair)
    result = [run("search", s) for s in starts]
    print("search", "".join(result).count("W"), flush=True)
    freeze(OUT / "preview_scores.json", {"starts": starts, "scores": result})


if __name__ == "__main__":
    main()
