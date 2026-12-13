"""Train a free-form Drafter. Optionally refresh its pilot from the block's Search games."""

import gzip
import json
import time
from itertools import combinations
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import torch

import ninjask
from pokezero.cycle_runner import files_at, freeze
from pokezero.direct_draft import load_drafter, save_drafter
from pokezero.duo_battle import duo_files, validate_team
from pokezero.duo_cup import K, points, policy_optimizer, update_policy
from pokezero.duo_draft import propose
from pokezero.model import load_checkpoint
from pokezero.pilot_replay import Pilot, play

# Equal-sized strata. The last two use normal 6-pick-3 singles.
FORMATS = {"pair": 2, "trio": 3, "limited": 6, "open": 6}
REVERSE = str.maketrans("WL", "LW")


def schedule(seed, step):
    """Shuffle each eight-update group, preserving format and opponent balance."""
    group, pos = divmod(step, 8)
    items = [(f, past) for f in FORMATS for past in (False, True)]
    Random(f"mix-{seed}-{group}").shuffle(items)
    return items[pos]


def search_round(step, fmt, past):
    """One of four six-member updates per shuffle. Rotate guest and pool together."""
    rotation = (("open", False), ("limited", True), ("limited", False), ("open", True))
    return (fmt, past) == rotation[(step // 8) % len(rotation)]


def menus(forms, fmt, n, rng):
    if fmt == "open":
        return [list(forms)] * n
    lo, hi = {"pair": (16, 32), "trio": (16, 64), "limited": (24, len(forms) - 1)}[fmt]
    return [rng.sample(forms, rng.randint(lo, hi)) for _ in range(n)]


def play_pairs(dex, pilot, cards):
    """Every card has two legs. Keep the first listed team's perspective."""
    games = []
    for a, b, seed in cards:
        games.extend(((a, b, seed), (b, a, seed)))
    line, _ = play(dex, games, pilot, turn_limit=256)
    if len(line) != len(games) or set(line) - set("WLDX"):
        raise ValueError("Incomplete or invalid seat pair")
    return line


def standings(line, count):
    """Decode combinations(range(count), 2) order, including a possible frozen guest."""
    if (
        count not in (K, K + 1)
        or len(line) != count * (count - 1)
        or set(line) - set("WLDX")
    ):
        raise ValueError("Invalid round robin")
    rows = [""] * count
    for i, (a, b) in enumerate(combinations(range(count), 2)):
        pair = line[2 * i : 2 * i + 2]
        rows[a] += pair
        rows[b] += pair.translate(REVERSE)
    return rows


def draft(model, index, dex, worlds, size, seed):
    teams, records = propose(model, index, [""] * len(worlds), worlds, seed, size=size)
    for team in teams:
        validate_team(dex, index.helper, team.split("]"), size)
    return teams, records


def train_step(
    model, index, optimizer, dex, pilot, forms, fmt, guest, batch, rng, *, search=None
):
    size = FORMATS[fmt]
    pools = menus(forms, fmt, batch, rng)
    worlds = [pool for pool in pools for _ in range(K)]
    teams, records = draft(model, index, dex, worlds, size, rng.getrandbits(62))
    groups = [teams[i : i + K] for i in range(0, len(teams), K)]
    if guest is not None:
        past, _ = draft(guest, index, dex, pools, size, rng.getrandbits(62))
        for group, other in zip(groups, past, strict=True):
            group.append(other)
    n = len(groups[0])
    # Independent game seeds, shared across the two seats of each card.
    start = rng.randrange(2**30 - batch * n * (n - 1))
    pairs = [pair for group in groups for pair in combinations(group, 2)]
    cards = [(a, b, start + i) for i, (a, b) in enumerate(pairs)]
    line = search(cards) if search else play_pairs(dex, pilot, cards)
    if len(line) != len(cards) * 2:
        raise ValueError("Incomplete cup scores")
    width = n * (n - 1)
    rows = [standings(line[i : i + width], n) for i in range(0, len(line), width)]
    updated = update_policy(
        model, index, optimizer, worlds, records, [r[:K] for r in rows]
    )
    return {
        "format": fmt,
        "teams": groups,
        "start": start,
        "games": line,
        "updated": updated,
        "informative": sum(len(set(map(points, r[:K]))) > 1 for r in rows),
    }


def evaluate(model, original, index, dexes, pilot, forms, seed, count):
    """Same unseen menus and independently drawn original opponents for every checkpoint."""
    tests = {}
    for fmt, size in FORMATS.items():
        rng = Random(f"eval-{seed}-{fmt}")
        worlds = menus(forms, fmt, count, rng)
        dex = dexes[size]
        own, _ = draft(model, index, dex, worlds, size, rng.getrandbits(62))
        foe, _ = draft(original, index, dex, worlds, size, rng.getrandbits(62))
        start = rng.randrange(2**30, 2**31 - count)
        cards = [
            (a, b, start + i) for i, (a, b) in enumerate(zip(own, foe, strict=True))
        ]
        line = play_pairs(dex, pilot, cards)
        tests[fmt] = {"teams": own, "opponents": foe, "start": start, "games": line}
    return tests


def train_block(inputs: Path, out: Path, parent, config, start, device):
    """A restartable block. All randomness for a training step is addressed by step number."""
    seed, batch, steps = (config[key] for key in ("seed", "batch", "steps"))
    if steps < 8 or steps % 8 or min(batch, config["test"], config["lr"]) <= 0:
        raise ValueError("Use a positive budget and a multiple of eight updates")
    if (parent is None) != (start == 0) or start % steps:
        raise ValueError("Unexpected previous block")
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    files = files_at(inputs)
    index, original = load_drafter(files, inputs / "drafter.pt", device)
    checkpoint = (parent or inputs) / "drafter.pt"
    _, model = load_drafter(files, checkpoint, device)
    optimizer = policy_optimizer(model, config["lr"], heads_only=True)
    previous = original
    if parent:
        _, previous = load_drafter(files, checkpoint, device)
        optimizer.load_state_dict(
            torch.load(parent / "optim.pt", weights_only=True, map_location="cpu")
        )

    def player(path):
        net, _ = load_checkpoint(path, map_location="cpu", npz_path=files["embeddings"])
        return Pilot(net.to(device))

    # Keep Raw evaluation fixed across generations, even when the training pilot changes.
    reference = player(files["player"])
    workers = config.get("search_workers", 0)
    training = files | {"player": parent / "player.pt"} if workers and parent else files
    pilot = reference if training is files else player(training["player"])
    buffers = []
    search_games = 0

    def search(cards):
        nonlocal search_games
        from pokezero.cycle_matches import SEARCH_SEED
        from pokezero.selfplay_search import search_pairs

        line, buf, _ = search_pairs(
            training, cards, seed=SEARCH_SEED, device=device, workers=workers
        )
        buffers.append(buf)
        search_games += len(line)
        print(f"Search: {len(line)} games, {buf.size} targets", flush=True)
        return line

    forms = list(index.legal_species)
    dexes = {6: index.helper.dex}
    with TemporaryDirectory() as tmp:
        for size in (2, 3):
            path = duo_files(files, Path(tmp) / str(size), size)["format_json"]
            dexes[size] = ninjask.Dex.load(str(path))

    out.mkdir(parents=True, exist_ok=True)
    if not start:
        freeze(
            out / "initial.json",
            evaluate(
                original, original, index, dexes, reference, forms, seed, config["test"]
            ),
        )
    games = informative = updates = timeouts = 0
    begin = time.monotonic()
    with gzip.open(
        out / "games.jsonl.gz", "xt", encoding="utf8", compresslevel=2
    ) as log:
        for step in range(start, start + steps):
            fmt, versus_past = schedule(seed, step)
            rng = Random(f"train-{seed}-{step}")
            rival = rng.choice([0, start]) if versus_past else None
            guest = None if rival is None else (previous if rival else original)
            use_search = bool(workers) and search_round(step, fmt, versus_past)
            row = train_step(
                model,
                index,
                optimizer,
                dexes[FORMATS[fmt]],
                pilot,
                forms,
                fmt,
                guest,
                batch,
                rng,
                search=search if use_search else None,
            )
            if workers:
                row["search"] = use_search
            log.write(json.dumps(row | {"step": step, "guest": rival}) + "\n")
            games += len(row["games"])
            timeouts += row["games"].count("X")
            informative += row["informative"]
            updates += int(row["updated"])
            if (step + 1) % 8 == 0:
                print(
                    f"step {step + 1}: {games} games in {time.monotonic() - begin:.1f}s",
                    flush=True,
                )
    save_drafter(out / "drafter.pt", model, index)
    torch.save(optimizer.state_dict(), out / "optim.pt")
    tests = evaluate(
        model, original, index, dexes, reference, forms, seed, config["test"]
    )
    freeze(out / "eval.json", tests)
    stats = {
        "step": start + steps,
        "updates": updates,
        "games": games,
        "timeouts": timeouts,
        "informative": informative,
        "cups": steps * batch,
        "scores": {k: points(v["games"]) for k, v in tests.items()},
    }
    if workers:
        from pokezero.selfplay_distill import distill_block

        info = distill_block(
            training, buffers, out, seed=seed + start + steps, device=device
        )
        if info["buffer"]["games"] != search_games:
            raise ValueError("Search scores and teacher records disagree")
        stats.update(
            search_games=search_games, search_positions=info["buffer"]["steps"]
        )
    freeze(out / "stats.json", stats)
    print(stats, flush=True)
    return stats


if __name__ == "__main__":
    # An importable entry point for the spawned Search workers on Modal.
    import sys

    root = Path(sys.argv[1])
    start = int(sys.argv[2])
    train_block(
        root,
        root / "result",
        root / "previous" if start else None,
        json.loads((root / "plan.json").read_bytes()),
        start,
        "cuda",
    )
