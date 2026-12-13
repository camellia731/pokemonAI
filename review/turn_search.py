"""Replay the earlier opening experiment and inspect the *actual* belief worlds."""

import json
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import torch

import ninjask
from review import bench_search as bs


def inspect_world(world):
    rows = []
    for switch in ("switch 2", "switch 3"):
        w = world.copy()
        w.set_logging(True)
        side = next(s for s in ("p1", "p2") if w.needs_choice(s))
        assert not w.needs_choice("p2" if side == "p1" else "p1")
        cursor = w.log_len()
        w.choose(side, switch)
        log = w.log(side, cursor)
        move = next(
            (line.split("|")[3] for line in log if line.startswith("|move|")), None
        )
        rows.append({"switch": switch, "move": move, "events": log})
    assert rows[0]["move"] == rows[1]["move"]
    return rows


@torch.inference_mode()
def main():
    previous = json.loads(bs.BASELINE.read_bytes())
    assert previous["foe"] == bs.game.FOE
    assert bs.asdict(bs.setup()) == previous["config"]
    out = {}
    build = ninjask.build_worlds_batch
    for label, team in previous["teams"].items():
        worlds = []

        def trace(trackers, teams, specs, *, destination=worlds):
            sims = build(trackers, teams, specs)
            for sp, sim in zip(specs, sims, strict=True):
                if sp[5]:
                    destination.append(
                        {
                            "seed": sp[4],
                            "assumptions": json.loads(sp[2]) if sp[2] else None,
                            "branches": inspect_world(sim) if sim is not None else None,
                        }
                    )
            return sims

        with (
            patch.object(ninjask, "build_worlds_batch", trace),
            redirect_stdout(StringIO()),
        ):
            new = bs.probe(team)
        old = previous[label]
        assert [(x["role"], x["seed"], x["side"]) for x in new] == [
            (x["role"], x["seed"], x["side"]) for x in old
        ]
        assert len(worlds) == 2 * len(bs.SEEDS) * 6
        stats = {
            "unchanged_openings": sum(
                a["chosen"] == b["chosen"]
                for a, b in zip(old, new, strict=True)
                if a["role"] != "pivot"
            ),
            "pivots": dict(
                Counter(
                    a["chosen"] + " -> " + b["chosen"]
                    for a, b in zip(old, new, strict=True)
                    if a["role"] == "pivot"
                )
            ),
            "pending": dict(
                Counter(
                    w["branches"][0]["move"] if w["branches"] else "rejected"
                    for w in worlds
                )
            ),
            "pivot_search_used": sum(x["used"] for x in new if x["role"] == "pivot"),
        }
        print(label, stats, flush=True)
        out[label] = {"decisions": new, "worlds": worlds, "summary": stats}
    Path("review/turn_search.json").write_text(
        json.dumps(out, allow_nan=False), encoding="utf8"
    )


if __name__ == "__main__":
    main()
