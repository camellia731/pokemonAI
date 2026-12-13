"""Learn relative preview scores on paired outcomes. No in-game parameter is trainable."""

from itertools import chain

import numpy as np
import torch

import ninjask
from experiments.condition_search.discover import Lab, player, read
from pokezero.model import observe_batch, unpack_rich_obs

from .data import OUT, save


def features(lab, pilot, pairs, orders):
    """Grab our side before either command. Opponent policy and hidden sets are never labels."""
    captured = []
    hook = pilot.net.preview_head2.register_forward_pre_hook(
        lambda _, args: captured.append(args[0])
    )
    try:
        for start in range(0, len(pairs), 32):
            part = pairs[start : start + 32]
            b = ninjask.Batch(lab.dex, len(part))
            b.reset_many(
                list(range(len(part))), *map(list, zip(*part, strict=True)), [1] * len(part)
            )
            obs = unpack_rich_obs(observe_batch(b, True, pilot.v), pilot.v)
            if not obs["preview"].all() or not (np.diff(obs["offsets"]) == 60).all():
                raise ValueError("Expected a complete preview grid")
            if obs["who"].tolist() != [[i, s] for i in range(len(part)) for s in (0, 1)]:
                raise ValueError("Unexpected seat order")
            if any(
                b.battle(i).legal_choices("p1") != ["team " + o for o in orders]
                for i in range(len(part))
            ):
                raise ValueError("Order mismatch")
            pilot.forward(obs)
    finally:
        hook.remove()
    x = torch.cat(captured).view(len(pairs), 2, 60, -1)[:, 0].double()
    return x - x.mean(1, keepdim=True)


def rewards(lines):
    if any(len(s) != 120 or set(s) - set("WLD") for s in lines):
        raise ValueError("Incomplete pair")
    points = {"W": 1.0, "D": 0.5, "L": 0.0}
    return (
        torch.tensor([[points[c] for c in s] for s in lines], dtype=torch.double)
        .view(-1, 60, 2)
        .mean(2)
    )


def fit(x, y, penalty):
    # Within one matchup, fitting centered scores equals fitting all pairwise differences.
    x = x.flatten(0, 1)
    y = (y - y.mean(1, keepdim=True)).flatten()
    gram = x.T @ x
    scale = gram.diag().mean() * penalty
    return torch.linalg.solve(gram + scale * torch.eye(len(gram), dtype=x.dtype), x.T @ y)


def metrics(x, y, w):
    scores = x @ w
    pick = scores.argmax(dim=1)
    # Descriptive only. Alternatives in a card share draws, so they are not independent.
    a, b = torch.triu_indices(y.shape[1], y.shape[1], offset=1)
    diff = y[:, a] - y[:, b]
    order = scores[:, a] - scores[:, b]
    active = diff != 0
    concordance = ((order * diff > 0).double() + 0.5 * (order == 0))[active]
    return {
        "points": float(y[torch.arange(len(y)), pick].sum()),
        "cards": len(y),
        "pair_accuracy": float(concordance.mean()) if len(concordance) else None,
        "pairs": len(concordance),
        "top4": float(y.gather(1, scores.topk(4).indices).max(1).values.mean()),
    }


def training_data():
    split = read(OUT / "split.json")
    blocks = split["train"] + split["dev"]
    scout = sorted(
        chain.from_iterable(read(OUT / f"scout{i}.json") for i in range(4)),
        key=lambda t: t["block"],
    )
    orders = scout[0]["orders"]
    if [r["block"] for r in scout] != list(range(len(blocks))) or any(
        r["orders"] != orders or len(r["scores"]) != 4 for r in scout
    ):
        raise ValueError("Missing block or action")
    lab, pilot = Lab(), player()
    x = features(lab, pilot, list(chain.from_iterable(blocks)), orders)
    y = rewards([s for r in scout for s in r["scores"]])
    w0 = pilot.net.preview_head2.weight.detach().flatten().double()
    n = len(split["train"]) * 4
    return x, y, w0, n, orders


def train():
    x, y, w0, n, orders = training_data()

    def inspect(w):
        return {"train": metrics(x[:n], y[:n], w), "dev": metrics(x[n:], y[n:], w)}

    # Match the original RMS logit scale on train. Bias cancels in every comparison.
    def normalize(w):
        return w * ((x[:n] @ w0).norm() / (x[:n] @ w).norm())

    weights = {}
    for penalty in (16.0, 1.0, 1 / 16):
        w = normalize(fit(x[:n], y[:n], penalty))
        weights[f"mix_{penalty}"] = normalize(w + w0)
        weights[f"fit_{penalty}"] = w
    diagnostics = {k: inspect(v) for k, v in weights.items()}
    best = max(weights, key=lambda k: diagnostics[k]["dev"]["points"])
    # Freeze one challenger even if dev does not beat baseline. No test-dependent selection.
    result = {
        "prior": inspect(w0),
        "candidates": diagnostics,
        "best": best,
        "orders": orders,
        "prior_weight": w0.tolist(),
        "weight": weights[best].float().tolist(),
    }
    save("fit", result)
    print(best, result["prior"], diagnostics)


if __name__ == "__main__":
    train()
