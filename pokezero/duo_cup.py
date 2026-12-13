"""Learn a partner at size 2, then entire 3- and 6-member singles teams."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from random import Random

import numpy as np
import torch

import ninjask
from pokezero import direct_draft, duo_draft
from pokezero.cycle_runner import files_at, freeze, hashes, read
from pokezero.duo_battle import duo_files, legal_pool, validate_team
from pokezero.mini_cup import INPUT, _games, _init, draw
from pokezero.teams import parse_packed_team

K = 4


def species(raw):
    return parse_packed_team(raw)[0].species


def design(helper, dex, *, seed, train, test, size=2, open_pool=None):
    """Use crossed anchors for pairs. In later cups the generator picks every member."""
    if open_pool is not None and size != 6:
        raise ValueError("Open cups require the six-member format")
    pool, excluded = legal_pool(helper)
    keys = sorted(pool)
    Random(f"split-{seed}").shuffle(keys)
    halves = [keys[::2], keys[1::2]]
    plan = {"halves": halves, "excluded": excluded, "train": [], "test": []}
    # Matching held items keeps the two anchors' legal partner choices identical.
    twins = []
    for half in halves if size == 2 else []:
        by_item = defaultdict(lambda: defaultdict(list))
        for key in half:
            for raw in pool[key]:
                item = parse_packed_team(raw)[0].item
                by_item[helper.resolve_item(item) if item else ""][key].append(raw)
        twins.append([group for group in by_item.values() if len(group) >= 2])
    for split, count in (("train", train), ("test", test)):
        check = split == "test"
        rng = Random(f"{split}-{seed}")
        for i in range(count):
            side = i % 2
            if size != 2:
                anchors = [""]
                rest = dict(pool)
            elif check:
                group = rng.choice(twins[side])
                anchors = [rng.choice(group[k]) for k in rng.sample(list(group), 2)]
                rest = {k: pool[k] for k in halves[1 - side]}
            else:
                anchors = [rng.choice(pool[rng.choice(halves[side])])]
                rest = {k: pool[k] for k in halves[side]}
                del rest[helper.base_species_key(species(anchors[0]))]
            menu, foes = [], []
            # Opponents are ordinary legal rentals in this world. Keep evaluation
            # opponents entirely separate from practice, even at species level.
            for _ in range(4 if check else 2):
                team = draw(rng, rest, helper, size)
                foes.append(validate_team(dex, helper, team, size))
                for raw in team:
                    sid = species(raw)
                    menu.append(sid)
                    del rest[helper.base_species_key(sid)]
            width = {2: 15, 3: 16, 6: 32}[size]
            menu.extend(
                species(rng.choice(rest[k])) for k in rng.sample(list(rest), width - len(menu))
            )
            rng.shuffle(menu)
            # Change only the generator's legal pool, preserving opponent draws
            # and seeds from the restricted cups for a given plan seed.
            if open_pool is not None:
                menu = list(open_pool)
            start = (int(check) << 30) + 4 * i
            row = {"anchors": anchors, "menu": menu, "foes": foes, "seed": start}
            if size != 2:
                row["size"] = size
            plan[split].append(row)
    return plan


def generate(model, index, cups, slot, seed):
    anchors, worlds = [], []
    for cup in cups:
        ally = cup["anchors"][slot]
        anchors.extend([ally] * K)
        worlds.extend([([species(ally)] if ally else []) + cup["menu"]] * K)
    partners, records = duo_draft.propose(
        model, index, anchors, worlds, seed, size=cups[0].get("size", 2)
    )
    return [partners[j : j + K] for j in range(0, len(partners), K)], worlds, records


def points(results):
    # X is a 1,000-turn timeout. Preserve it separately from an engine draw.
    if not results or set(results) - set("WLDX"):
        raise ValueError("Missing or invalid game outcome")
    return 0.5 + (results.count("W") - results.count("L")) / (2 * len(results))


def games(exe, dex, helper, cups, slot, teams, *, final=False):
    """Common opponents and seeds per task. Return both seats for every proposal."""
    cards = []
    for c, partners in zip(cups, teams, strict=True):
        for partner in partners:
            generated = partner.split("]")
            if not all(species(raw) in c["menu"] for raw in generated):
                raise ValueError("Partner outside the available species")
            anchor = c["anchors"][slot]
            own = validate_team(
                dex, helper, ([anchor] if anchor else []) + generated, c.get("size", 2)
            )
            for j in range(2, 4) if final else range(2):
                cards.append((own, c["foes"][j], c["seed"] + j))
    # Identical submissions (e.g. K=1 also won practice) must get the very same games.
    unique = list(dict.fromkeys(cards))
    width = 64
    blocks = [unique[i : i + width] for i in range(0, len(unique), width)]
    outcomes = "".join(exe.map(partial(_games, allow_timeout=True), blocks))
    if len(outcomes) != 2 * len(unique) or set(outcomes) - set("WLDX"):
        raise ValueError("Incomplete tournament")
    if "X" in outcomes:
        print("1,000-turn draws", outcomes.count("X"), flush=True)
    lookup = {c: outcomes[2 * i : 2 * i + 2] for i, c in enumerate(unique)}
    scores = iter(lookup[c] for c in cards)
    return [[next(scores) + next(scores) for _ in ps] for ps in teams], len(outcomes)


def advantages(rows):
    # Baseline independent of this proposal: average of the other K-1 rollouts.
    y = torch.tensor([[points(line) for line in row] for row in rows])
    return ((y - y.mean(1, keepdim=True)) * K / (K - 1)).flatten()


def policy_optimizer(model, lr, heads_only):
    # Limit global drift when a single game score supervises six sets at once.
    if heads_only:
        model.requires_grad_(False)
        for head in (model.sp_head, model.mega_head, model.it_head, model.ab_head, model.mv_head):
            head.requires_grad_(True)
    return torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0
    )


def update_policy(model, index, optimizer, worlds, records, results):
    """One on-policy update, using only samples from the current generator."""
    weights = advantages(results)
    if not torch.count_nonzero(weights):
        return False
    optimizer.zero_grad(set_to_none=True)
    device = next(model.parameters()).device
    weights = weights.to(device)
    width = (768 if device.type == "cuda" else 128) // len(records[0].slots)
    for j in range(0, len(records), width):
        chunk = slice(j, j + width)
        lp = duo_draft.log_probs(model, index, worlds[chunk], records[chunk])
        (-(weights[chunk] * lp).sum() / len(records)).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return True


def train_policy(model, index, cups, exe, dex, out, *, batch, seed, lr, heads_only=False):
    optimizer = policy_optimizer(model, lr, heads_only)
    history = []
    for i in range(0, len(cups), batch):
        rows = cups[i : i + batch]
        choices, worlds, records = generate(model, index, rows, 0, seed + i)
        results, _ = games(exe, dex, index.helper, rows, 0, choices)
        update_policy(model, index, optimizer, worlds, records, results)
        history.extend(
            {"partners": ps, "results": rs} for ps, rs in zip(choices, results, strict=True)
        )
        print("train", len(history), "/", len(cups), flush=True)
    freeze(out / "train.json", history)
    direct_draft.save_drafter(out / "drafter.pt", model, index)


def train_stats(history):
    return {
        "games": 4 * sum(len(set(r["partners"])) for r in history),
        "informative": sum(len(set(map(points, r["results"]))) > 1 for r in history),
    }


def evaluate(model, index, cups, exe, dex, seed):
    """Use the same species draw, practice seeds and scoring seeds for both anchors."""
    twins = "size" not in cups[0]
    proposals = [generate(model, index, cups, j, seed)[0] for j in range(2 if twins else 1)]
    report = [[] for _ in cups]
    total = 0
    for slot, teams in enumerate(proposals):
        practice, n = games(exe, dex, index.helper, cups, slot, teams)
        selected = [max(range(K), key=lambda j: points(rs[j])) for rs in practice]
        entries = [[ps[0], ps[best]] for ps, best in zip(teams, selected, strict=True)]
        if twins:
            for entry, other in zip(entries, proposals[1 - slot], strict=True):
                entry.append(other[0])
        final, m = games(exe, dex, index.helper, cups, slot, entries, final=True)
        total += n + m
        for i, scores in enumerate(final):
            report[i].append(
                {
                    "partners": teams[i],
                    "practice": practice[i],
                    "selected": selected[i],
                    "first": scores[0],
                    "best": scores[1],
                    **({"swap": scores[2]} if twins else {}),
                }
            )
    return report, total


def summary(before, after):
    """Resample whole paired worlds, never individual seats, leads or anchors."""
    if len(before) != len(after) or not before:
        raise ValueError("Missing paired test worlds")
    ids = np.random.default_rng(0).integers(len(after), size=(5000, len(after)))

    def contrast(delta):
        lo, hi = np.quantile(delta[ids].mean(axis=1), [0.025, 0.975])
        return {"mean": float(delta.mean()), "interval": [float(lo), float(hi)]}

    def scores(report, key):
        return np.array([np.mean([points(r[key]) for r in pair]) for pair in report])

    result = {}
    for tag, rows in (("before", before), ("after", after)):
        if "swap" not in rows[0][0]:
            result[tag] = {k: float(scores(rows, k).mean()) for k in ("first", "best")}
            continue
        first, best, swap = [scores(rows, k) for k in ("first", "best", "swap")]
        result[tag] = {
            "first": first.mean(),
            "best": best.mean(),
            "swap": swap.mean(),
            "context": contrast(first - swap),
            "different_species": sum(
                species(a["partners"][0]) != species(b["partners"][0]) for a, b in rows
            ),
        }
    for key in ("first", "best"):
        result[key + "_gain"] = contrast(scores(after, key) - scores(before, key))
    if "swap" not in after[0][0]:
        return result
    result["context_gain"] = contrast(
        (scores(after, "first") - scores(after, "swap"))
        - (scores(before, "first") - scores(before, "swap"))
    )
    return result


def run(
    out,
    *,
    inputs=INPUT,
    seed=9137,
    train=768,
    test=128,
    batch=32,
    lr=0.0001,
    workers=4,
    score_only=False,
    size=2,
    start_from=None,
    train_only=False,
    heads_only=False,
    open_pool=False,
):
    if min(train, test, batch, workers) < 1 or not np.isfinite(lr) or lr <= 0 or seed < 0:
        raise ValueError("Expected positive budgets and nonnegative seed")
    if score_only and not all(
        (out / name).is_file() for name in ("plan.json", "train.json", "drafter.pt")
    ):
        raise FileNotFoundError("No saved training run to evaluate")
    if out.exists() and not score_only:
        raise FileExistsError(f"Choose a new output path: {out}")
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    files = files_at(inputs)
    parent = (start_from or inputs) / "drafter.pt"
    index, model = direct_draft.load_drafter(files, parent, "cpu")
    duo = duo_files(files, out, size)
    dex = ninjask.Dex.load(str(duo["format_json"]))
    plan = design(
        index.helper,
        dex,
        seed=seed,
        train=train,
        test=test,
        size=size,
        open_pool=index.legal_species if open_pool else None,
    )
    if size != 2 or start_from:
        plan.update(size=size, parent=hashes({"model": parent})["model"])
    if heads_only:
        plan["heads_only"] = True
    if open_pool:
        plan["open_pool"] = True
    freeze(
        out / "plan.json",
        plan
        | {
            "seed": seed,
            "k": K,
            "batch": batch,
            "lr": lr,
            "hashes": hashes(files | {"drafter": inputs / "drafter.pt"}),
        },
    )
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(duo,)) as exe:
        if not score_only:
            train_policy(
                model,
                index,
                plan["train"],
                exe,
                dex,
                out,
                batch=batch,
                seed=seed,
                lr=lr,
                heads_only=heads_only,
            )
        stats = train_stats(read(out / "train.json"))
        if train_only:
            return stats
        reports = {}
        for name, path in (("before", inputs), ("after", out)):
            index, model = direct_draft.load_drafter(files, path / "drafter.pt", "cpu")
            reports[name], n = evaluate(model, index, plan["test"], exe, dex, seed + 2**32)
            freeze(out / (name + ".json"), reports[name])
            stats[name + "_games"] = n
            print(name, n, "games", flush=True)
        if parent != inputs / "drafter.pt":
            index, model = direct_draft.load_drafter(files, parent, "cpu")
            previous, n = evaluate(model, index, plan["test"], exe, dex, seed + 2**32)
            freeze(out / "parent.json", previous)
            stats["parent_games"] = n
    result = summary(**reports) | {"train": train, "test": test, "counts": stats}
    if parent != inputs / "drafter.pt":
        result["from_parent"] = summary(previous, reports["after"])
    freeze(out / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--inputs", type=Path, default=INPUT)
    for k, n in {"seed": 9137, "train": 768, "test": 128, "batch": 32, "workers": 4}.items():
        parser.add_argument("--" + k, type=int, default=n)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--size", type=int, choices=(2, 3, 6), default=2)
    parser.add_argument("--start-from", type=Path, help="Previous cup directory with drafter.pt")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument(
        "--open-pool", action="store_true", help="Use all legal forms in six-member cups"
    )
    parser.add_argument(
        "--heads-only",
        action="store_true",
        help="Update species, Mega, item, ability and move choices only",
    )
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="Retry evaluation with the same plan and trained model",
    )
    print(run(**vars(parser.parse_args())))
