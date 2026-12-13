"""Learn to build one six for a field, with optional feedback from a few trials."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pokezero.cycle_runner import digest, files_at, freeze, hashes, read
from pokezero.mini_cup import INPUT, TASKS, engine, paired_games
from pokezero.preview_grid import _halves


@torch.no_grad()
def encode(dex, pilot, teams, panel):
    """Frozen shared battle Transformer, before either side has chosen a lineup."""
    own, foe, g = _halves(dex, teams, panel, pilot.v, "cpu")
    n, m = len(teams), len(panel)
    a, b = torch.arange(n).repeat(m), torch.arange(m).repeat_interleave(n)
    ids, mon = [torch.cat((left[a], right[b]), dim=1) for left, right in zip(own, foe, strict=True)]
    v, _, _, tokens, _ = pilot.net.encode_state(
        ids.long(), mon, g.expand(n * m, -1), pilot.tables, need_aux=False
    )
    # Each of the six own tokens already attends to both teams. Public enemies only.
    return tokens[:, :6].reshape(m, n, 6, -1), v.reshape(m, n)


class CupBuilder(nn.Module):
    """Learn both a prior and how feedback transfers between teams within a cup.

    Tensor axes are [..., opponent, candidate, member, feature]. The first k
    candidates have practice results. No position, species or tournament ID.
    """

    def __init__(self, dim, width=64):
        super().__init__()
        self.member = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width), nn.GELU())
        self.team = nn.Sequential(nn.Linear(2 * width, width), nn.GELU())
        self.prior = nn.Linear(width, 1)
        self.similarity = nn.Linear(width, width, bias=False)

    def forward(self, tokens, value, practice):
        x = self.member(tokens)
        z = self.team(torch.cat((x.mean(-2), x.amax(-2)), dim=-1))
        before = value + self.prior(z).squeeze(-1)
        k = practice.shape[-1]
        if practice.shape != before[..., :k].shape or not torch.isfinite(practice).all():
            raise ValueError("Invalid practice panel")
        if not k:
            return before
        # Learn a feature map for a ridge update. Its scale relative to I is learned.
        h = self.similarity(z)
        kernel = h @ h[..., :k, :].transpose(-1, -2)
        errors = practice - before[..., :k]
        system = kernel[..., :k, :] + torch.eye(k, device=h.device, dtype=h.dtype)
        weights = torch.linalg.solve(system, errors.unsqueeze(-1))
        return before + (kernel @ weights).squeeze(-1)


def scores(line, m):
    return (
        torch.tensor([{"W": 1.0, "L": -1.0, "D": 0.0}[c] for c in line]).reshape(-1, m, 2).mean(-1)
    )


def outcomes(cup, line, k):
    """Separate support from query, averaging seats and independent query repeats."""
    m, n = len(cup["panel"]), len(cup["teams"])
    r, rem = divmod(len(cup["seeds"]), m)
    if (
        rem
        or r < 2
        or not 0 < k <= n
        or len(line) != 2 * m * (k + (r - 1) * n)
        or set(line) - set("WLD")
    ):
        raise ValueError("Incomplete or invalid cup")
    points = scores(line, m)
    return points[:k].T, points[k:].reshape(-1, n, m).mean(0).T


def fit(train, *, seed, epochs, lr, batch_size):
    """Episodic training. Backpropagate through adaptation on the practice games."""
    if epochs < 1 or batch_size < 1 or not np.isfinite(lr) or lr <= 0:
        raise ValueError("Invalid learning budget")
    torch.manual_seed(seed)
    tokens, value, practice, target = [torch.stack(xs) for xs in zip(*train, strict=True)]
    builder = CupBuilder(tokens.shape[-1])
    opt = torch.optim.AdamW(builder.parameters(), lr=lr)
    losses = []
    for _ in range(epochs):
        total = 0.0
        for ids in torch.randperm(len(train)).split(batch_size):
            k = int(torch.randint(practice.shape[-1] + 1, ()))
            pred = builder(tokens[ids], value[ids], practice[ids, :, :k])
            loss = (pred - target[ids]).square().mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite prediction loss")
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(ids)
        losses.append(total / len(train))
    return builder.eval(), losses


@torch.no_grad()
def propose(builder, tokens, value, practice):
    """One decision shared by all opponents. No access to subsequent games."""
    means = builder(tokens, value, practice).mean(0)
    if not torch.isfinite(means).all():
        raise ValueError("Non-finite proposal")
    return int(means.argmax())


@torch.no_grad()
def adapt(model, tokens, value, trials, measure):
    """Each call depends only on earlier outcomes. None runs the Value baseline."""
    m, n = value.shape
    if not 0 <= trials <= n:
        raise ValueError("Practice budget exceeds proposals")
    scores = value.new_empty((m, 0))
    order = list(range(n))
    trace = []
    for k in range(trials + 1):
        if model is None:
            estimate = value[:, order].mean(0)
        else:
            estimate = model(tokens[:, order], value[:, order], scores).mean(0)
        if not torch.isfinite(estimate).all():
            raise ValueError("Non-finite proposal")
        pick = order[int((scores.mean(0) if model is None and k else estimate).argmax())]
        if k == trials:
            return pick, trace
        # Greedy without replacement, including transfer to untested candidates.
        i = order.pop(k + int(estimate[k:].argmax()))
        order.insert(k, i)
        feedback = measure(i)
        if feedback.shape != (m,) or not (feedback.abs() <= 1).all():
            raise ValueError("Bad practice results")
        scores = torch.cat((scores, feedback[:, None]), dim=1)
        trace.append({"best": pick, "tried": i, "results": feedback.tolist()})


@torch.no_grad()
def audit(builder, features, practice, target, *, all_trials=None):
    tokens, value = features
    picks = {"player_value": int(value.mean(0).argmax())}
    for k in range(practice.shape[-1] + 1):
        support = practice[..., :k]
        if k:
            picks[f"best_trial_{k}"] = int(support.mean(0).argmax())
        picks[f"builder_{k}"] = propose(builder, tokens, value, support)
    trace = {}
    if all_trials is not None:
        # Only the requested column is revealed after each proposal. Never query target.
        k = practice.shape[-1]
        chosen, steps = adapt(builder, tokens, value, k, lambda i: all_trials[:, i])
        best, baseline = adapt(None, tokens, value, k, lambda i: all_trials[:, i])
        picks["value_best"] = best
        picks["adaptive"] = chosen
        trace = {
            "trace": steps,
            "practice": all_trials.tolist(),
            "value_trials": [r["tried"] for r in baseline],
        }
    points = (1 + target.mean(0)) / 2
    return dict(
        picks=picks,
        scores={
            "uniform": float(points.mean()),
            **{name: float(points[i]) for name, i in picks.items()},
        },
        **trace,
    )


def summary(rows, k):
    results = {}
    for task in ("all", *TASKS):
        group = [r["scores"] for r in rows if task == "all" or r["task"] == task]
        if not group:
            continue
        scores = {name: np.array([r[name] for r in group]) for name in group[0]}
        if "adaptive" in scores:
            delta = scores["adaptive"] - scores["value_best"]
        else:
            delta = scores[f"builder_{k}"] - scores[f"best_trial_{k}"]
        results[task] = {
            "cups": len(group),
            "rates": {a: float(b.mean()) for a, b in scores.items()},
            "paired_delta": float(delta.mean()),
            "paired_se": float(delta.std(ddof=1) / np.sqrt(len(delta))) if len(delta) > 1 else None,
            "better": int((delta > 0).sum()),
            "worse": int((delta < 0).sum()),
        }
    return results


def run(folder, files, *, epochs, lr, batch_size, active=False):
    plan = read(folder / "plan.json")
    if hashes(files) != plan["hashes"]:
        raise ValueError("Changed model or format")
    k = plan["practice"]
    dex, pilot = engine(files)

    def data(split):
        for cup, line in zip(plan[split], read(folder / f"{split}.json"), strict=True):
            yield (*encode(dex, pilot, cup["teams"], cup["panel"]), *outcomes(cup, line, k))

    path = folder / "builder.pt"
    config = {"epochs": epochs, "lr": lr, "batch_size": batch_size, "seed": plan["seed"]}
    inputs = {s: digest(folder / f"{s}.json") for s in ("plan", "train")}
    if not path.exists():
        model, loss = fit(list(data("train")), **config)
        with path.open("xb") as f:
            torch.save(
                {
                    "weights": model.state_dict(),
                    "loss": loss,
                    "inputs": inputs,
                    "config": config,
                    "hashes": plan["hashes"],
                },
                f,
            )
    ckpt = torch.load(path, weights_only=True, map_location="cpu")
    if ckpt["inputs"] != inputs or ckpt["config"] != config:
        raise ValueError("Use a fresh directory for a different training run")
    model = CupBuilder(pilot.net.config.token_dim)
    model.load_state_dict(ckpt["weights"])
    model.eval()
    rows = []
    for c, (x, v, p, y) in zip(plan["test"], data("test"), strict=True):
        practice = None
        if active:
            # Complete the practice table off-policy for matched replays. Retain
            # the first k columns exactly, including any numerical tiebreaks.
            m = len(c["panel"])
            extra = [
                (t, f, c["seeds"][j]) for t in c["teams"][k:] for j, f in enumerate(c["panel"])
            ]
            line = "".join(
                paired_games(dex, pilot, extra[i : i + 96]) for i in range(0, len(extra), 96)
            )
            practice = torch.cat([p, scores(line, m).T], dim=1)
        rows.append(dict(task=c["task"], **audit(model, (x, v), p, y, all_trials=practice)))
    report = summary(rows, k)
    freeze(
        folder / ("active.json" if active else "report.json"),
        {
            "summary": report,
            "rows": rows,
            "model": digest(path),
            "audit": digest(folder / "test.json"),
        },
    )
    print("Training loss", ckpt["loss"][0], "->", ckpt["loss"][-1])
    for kind, values in report.items():
        print(kind, values)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--inputs", type=Path, default=INPUT)
    cli.add_argument("--epochs", type=int, default=20)
    cli.add_argument("--lr", type=float, default=0.001)
    cli.add_argument("--batch-size", type=int, default=16)
    cli.add_argument(
        "--active",
        action="store_true",
        help="Also replay adaptive practice and best of Value top-k",
    )
    args = vars(cli.parse_args())
    torch.set_num_threads(2)
    run(files=files_at(args.pop("inputs")), **args)
