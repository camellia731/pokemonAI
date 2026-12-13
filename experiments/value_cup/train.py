"""Bootstrap a single symmetric position evaluator from terminal scores."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .features import DIM
from .play import Value, corpus, write
from .roster import HOLDOUT, POOL


def fit(out, pool, seed, warmup, per_round, rounds):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    net = Value(DIM)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    path, log = None, []
    batches = []
    for r in range(rounds + 1):
        start = monotonic()
        count = warmup if r == 0 else per_round
        base = seed + 100000 * r
        tasks = [(path, base + i) for i in range(count)]
        games = list(pool.map(corpus, tasks, chunksize=8))
        x = np.concatenate([f for f, _, _ in games])
        y = np.concatenate([np.full(len(f), s, np.float32) for f, s, _ in games])
        batches.append((torch.from_numpy(x), torch.from_numpy(y)))
        inputs, targets = (torch.cat(z) for z in zip(*batches[-2:]))
        losses = []
        for _ in range(6):
            total = 0
            for ix in torch.randperm(len(inputs)).split(256):
                loss = (net(inputs[ix]) - targets[ix]).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += len(ix) * loss.item()
            losses.append(total / len(inputs))
        if not np.isfinite(losses).all():
            raise ValueError("Non-finite loss")
        path = out / f"value-{r}.pt"
        torch.save(net.state_dict(), path)
        row = {
            "round": r,
            "games": count,
            "states": len(x),
            "timeouts": sum(t for _, _, t in games),
            "seed": base,
            "losses": losses,
            "seconds": round(monotonic() - start, 2),
        }
        log.append(row)
        print(row, flush=True)
    write(out / "train.json", {"log": log, "pool": POOL, "unseen": HOLDOUT})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--seed", type=int, default=47381)
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--warmup", type=int, default=4096)
    cli.add_argument("--per-round", type=int, default=768)
    cli.add_argument("--rounds", type=int, default=2)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(args.workers) as pool:
        fit(args.out, pool, args.seed, args.warmup, args.per_round, args.rounds)
