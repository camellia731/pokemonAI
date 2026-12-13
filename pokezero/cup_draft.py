"""Generate a legal team and choose which proposals to practice in a new field."""

import argparse
from pathlib import Path
from random import Random

import torch

from pokezero.cup_builder import CupBuilder, adapt, encode, scores
from pokezero.cycle_candidates import _check_roster, _legal, _sets
from pokezero.cycle_runner import digest, files_at, freeze, hashes, read
from pokezero.direct_draft import complete_team
from pokezero.mini_cup import (
    INPUT,
    POOL,
    candidates,
    engine,
    paired_games,
    rentals,
    variants,
)
from pokezero.teams import FormatHelper


def draft(folder, inputs, *, field, parent, slots, proposals, trials, seed, baseline=False):
    files = files_at(inputs)
    checkpoint = folder / "builder.pt"
    dex, pilot = engine(files)
    model = None
    if not baseline:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if hashes(files) != state["hashes"]:
            raise ValueError("Builder trained with another player or format")
        model = CupBuilder(pilot.net.config.token_dim)
        model.load_state_dict(state["weights"])
        model.eval()
    panel = (
        read(POOL)["history"] if field is None else field.read_text(encoding="utf8").splitlines()
    )
    fmt = read(files["format_json"])
    helper = FormatHelper(fmt, dex)
    _check_roster(panel)
    if not all(_legal(helper, t, _sets(t)) for t in panel):
        raise ValueError("Illegal practice opponent")
    if parent is None and set(slots) != set(range(1, 7)):
        raise ValueError("Supply a packed parent to keep slots")
    if proposals is None:
        if parent is not None:
            raise ValueError("Use --proposals for conditional Drafter completion")
        rng = Random(seed)
        teams = candidates(rng, rentals(helper), helper, fmt["learnsets"], "rental")
        x, v = encode(dex, pilot, teams, panel)
        first, _ = adapt(model, x, v, 0, None)
        edited = variants(rng, teams[first].split("]"), fmt["learnsets"])
        teams.extend(t for t in edited if t != teams[first])
        source = {"rental_pick": first}
    else:
        examples = (
            read(POOL)["history"] if parent is None else [parent.read_text(encoding="utf8").strip()]
        )
        teams, _, _ = complete_team(
            examples,
            files,
            inputs / "drafter.pt",
            parent=0,
            slots=[i - 1 for i in slots],
            proposals=proposals,
            seed=seed,
        )
        source = {"drafter": digest(inputs / "drafter.pt")}
    _check_roster(teams)
    if not all(_legal(helper, t, _sets(t)) for t in teams):
        raise ValueError("Invalid candidate")
    x, v = encode(dex, pilot, teams, panel)
    seeds = Random(f"practice-{seed}").sample(range(2**32, 2**33), len(panel))

    def measure(i):
        cases = [(teams[i], foe, s) for foe, s in zip(panel, seeds, strict=True)]
        return scores(paired_games(dex, pilot, cases), len(panel))[0]

    pick, trace = adapt(model, x, v, trials, measure)
    return dict(
        builder={"player_value": digest(files["player"])} if baseline else digest(checkpoint),
        **source,
        seed=seed,
        teams=teams,
        panel=panel,
        practice_seeds=seeds,
        trace=trace,
        pick=pick,
        packed=teams[pick],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--inputs", type=Path, default=INPUT)
    cli.add_argument("--field", type=Path, help="Practice opponents, one packed six per line")
    cli.add_argument("--parent", type=Path, help="Optional file with one packed six")
    cli.add_argument("--slots", type=int, nargs="+", default=list(range(1, 7)))
    cli.add_argument(
        "--proposals", type=int, help="Use this many frozen Drafter proposals instead of rentals"
    )
    cli.add_argument("--trials", type=int, default=0)
    cli.add_argument(
        "--baseline", action="store_true", help="Try Value leaders and take the practice winner"
    )
    cli.add_argument("--seed", type=int, default=12002)
    args = vars(cli.parse_args())
    out = args.pop("out")
    torch.set_num_threads(2)
    result = draft(**args)
    freeze(out, result)
    print(result["packed"])
