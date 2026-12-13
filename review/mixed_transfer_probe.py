"""Cross the G0 and G8 generators and Raw pilots on two frozen panels."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from pokezero.cycle_runner import digest, files_at, freeze, hashes, read
from pokezero.direct_draft import load_drafter
from pokezero.duo_battle import validate_team
from pokezero.duo_cup import points
from pokezero.mini_cup import INPUT, engine
from pokezero.model import load_checkpoint
from pokezero.pilot_replay import Pilot, play
from pokezero.selfplay_cup import draft
from review.mixed_budget_probe import RUN, estimate

HISTORY = Path("experiments/cycle_live/inputs/validation.json.gz")
LAST = RUN / "step-0128"
REPEATS = 4
SEED = 593170
START = 1881700000
ARMS = {"initial": (0, 0), "drafter": (8, 0), "pilot": (0, 8), "joint": (8, 8)}


def manifest():
    files = files_at(INPUT)
    return {
        "inputs": hashes(files),
        "old_drafter": digest(INPUT / "drafter.pt"),
        "new_drafter": digest(LAST / "drafter.pt"),
        "new_pilot": digest(LAST / "player.pt"),
        "source": digest(HISTORY),
        "seed": SEED,
        "start": START,
        "repeats": REPEATS,
    }


def panels():
    files = files_at(INPUT)
    index, initial = load_drafter(files, INPUT / "drafter.pt", "cpu")
    _, current = load_drafter(files, LAST / "drafter.pt", "cpu")
    historical = json.loads(gzip.decompress(HISTORY.read_bytes()))["source"]
    valid, excluded = [], {}
    for i, team in enumerate(historical):
        try:
            validate_team(index.helper.dex, index.helper, team.split("]"), 6)
        except ValueError as error:
            excluded[str(i)] = str(error)
        else:
            valid.append(team)
    if len(valid) != 139 or len(set(valid)) != len(valid):
        raise ValueError("Unexpected historical panel")
    pools = [list(index.legal_species)] * len(valid)

    def generate(model, seed):
        return [
            t
            for rep in range(REPEATS)
            for t in draft(model, index, index.helper.dex, pools, 6, seed + rep)[0]
        ]

    own = {0: generate(initial, SEED), 8: generate(current, SEED)}
    foes = {"generated": generate(initial, SEED + 100), "historical": valid * REPEATS}
    if set(foes["generated"] + valid).intersection(own[0] + own[8]):
        raise ValueError("Opponent and proposal overlap")
    return own, foes, excluded


def init():
    global dex, pilots
    torch.set_num_threads(2)
    files = files_at(INPUT)
    dex, old = engine(files)
    net, _ = load_checkpoint(
        LAST / "player.pt", map_location="cpu", npz_path=files["embeddings"]
    )
    pilots = {0: old, 8: Pilot(net)}


def games(job):
    pilot, cards = job
    cases = [leg for a, b, seed in cards for leg in ((a, b, seed), (b, a, seed))]
    line, _ = play(dex, cases, pilots[pilot], foe=pilots[0], turn_limit=1000)
    if len(line) != len(cases):
        raise ValueError("Incomplete paired games")
    return line


def collect(path, workers):
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(2)
    own, foes, excluded = panels()
    results = {}
    with ProcessPoolExecutor(workers, initializer=init) as pool:
        for panel, opponents in foes.items():
            results[panel] = {}
            for arm, (builder, pilot) in ARMS.items():
                cards = [
                    (team, foe, START + i)
                    for i, (team, foe) in enumerate(
                        zip(own[builder], opponents, strict=True)
                    )
                ]
                jobs = [(pilot, cards[i : i + 64]) for i in range(0, len(cards), 64)]
                results[panel][arm] = "".join(pool.map(games, jobs))
                print(panel, arm, "complete", flush=True)
    freeze(path, {"plan": manifest(), "excluded": excluded, "games": results})


def summarize(path):
    data = read(path)
    if data["plan"] != manifest():
        raise ValueError("Different inputs")
    result = {"excluded": data["excluded"]}
    deltas = {}
    for panel, arms in data["games"].items():
        if arms.keys() != ARMS.keys() or any(
            len(s) != 2 * REPEATS * 139 for s in arms.values()
        ):
            raise ValueError("Incomplete panel")
        scores = {
            arm: np.array([points(x) for x in s])
            .reshape(REPEATS, -1, 2)
            .mean(axis=(0, 2))
            for arm, s in arms.items()
        }
        deltas[panel] = scores["joint"] - scores["initial"]
        result[panel] = {
            "arms": {
                a: {
                    "pct": estimate(v),
                    "wins": arms[a].count("W"),
                    "timeouts": arms[a].count("X"),
                    "draws": arms[a].count("D"),
                }
                for a, v in scores.items()
            },
            "changes_pp": {
                a + "-" + b: estimate(scores[a] - scores[b])
                for a, b in [
                    ("joint", "initial"),
                    ("drafter", "initial"),
                    ("pilot", "initial"),
                    ("joint", "drafter"),
                    ("joint", "pilot"),
                ]
            },
        }
    result["historical_minus_generated_gain_pp"] = estimate(
        deltas["historical"] - deltas["generated"]
    )
    return result


@torch.no_grad()
def belief_test():
    """Same own teams for both checkpoints, before either player picks three."""
    import ninjask
    from pokezero.model import observe_batch, unpack_rich_obs
    from pokezero.train import TeamTargetEncoder, compute_belief_loss

    torch.set_num_threads(2)
    own, foes, _ = panels()
    init()
    targets = TeamTargetEncoder(read(files_at(INPUT)["format_json"]))
    n = len(foes["historical"]) // REPEATS
    panels_by_name = {k: v[:n] for k, v in foes.items()}
    panels_by_name["G8"] = own[8][n : 2 * n]
    output = {}
    for name, teams in panels_by_name.items():
        batch = ninjask.Batch(dex, n)
        batch.reset_many(
            list(range(n)), own[8][:n], teams, list(range(START, START + n))
        )
        obs = unpack_rich_obs(observe_batch(batch, True, pilots[0].v), pilots[0].v)
        rows = np.flatnonzero(obs["who"][:, 1] == 0)
        if len(rows) != n or not obs["preview"][rows].all():
            raise ValueError("Unexpected preview size")
        ids = obs["ids"][rows]
        if ids[:, 6:, 1:].any():
            raise ValueError("Opponent private data visible at team preview")
        mb = {"ids": torch.from_numpy(ids).long()}
        labels = [
            targets.extract_foe_targets(row, teams[game])
            for row, game in zip(ids, obs["who"][rows, 0], strict=True)
        ]
        for k, col in zip(
            ("foe_item", "foe_ability", "foe_moves"), zip(*labels), strict=True
        ):
            mb[k] = torch.tensor(np.stack(col), dtype=torch.long)
        if (mb["foe_item"] == 0).any() or (mb["foe_moves"] == 0).all(-1).any():
            raise ValueError("Missing labels")
        output[name] = {}
        move_recall = {}
        for g, p in pilots.items():
            _, _, _, tokens, _ = p.net.encode_state(
                mb["ids"],
                torch.from_numpy(obs["mon_feat"][rows]),
                torch.from_numpy(obs["global_feat"][rows]),
                p.tables,
                need_aux=False,
            )
            belief = p.net.predict_opponent_belief(tokens, p.tables)
            _, metrics = compute_belief_loss(belief[:3], mb)
            output[name][g] = {k: v for k, v in metrics.items() if k != "belief_loss"}
            top = belief[0][..., 1:].topk(4, dim=-1).indices + 1
            target = mb["foe_moves"]
            hits = (top.unsqueeze(-1) == target.unsqueeze(-2)).any(dim=-2)
            recall = hits.sum(-1) / (target > 0).sum(-1)
            move_recall[g] = recall.double().mean(1).numpy()
            if not np.isclose(move_recall[g].mean(), metrics["belief_top4_recall"]):
                raise ValueError("Disagreement with training metric")
        output[name]["move_recall_change_pp"] = estimate(
            move_recall[8] - move_recall[0]
        )
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path)
    cli.add_argument("--play", action="store_true")
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument(
        "--belief", action="store_true", help="Also check preview predictions"
    )
    args = cli.parse_args()
    if args.play:
        collect(args.path, args.workers)
    print(json.dumps(summarize(args.path), indent=2))
    if args.belief:
        print(json.dumps(belief_test(), indent=2))
