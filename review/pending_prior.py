"""Offline opening replay. Forecast from the pivot player's six worlds only."""

import json
from collections import Counter
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import torch

import ninjask
from pokezero import search
from review import bench_search as bs

HERE = Path(__file__).parent
SEATS = ("p1", "p2")


def forecasts(team, pivot_team, n_worlds):
    """Stop at the first player's pre-pruning priors, before either submits a move."""
    cards = [
        {"pair_id": i, "seed": s, "t1": pivot_team, "t2": team, "bucket": "probe"}
        for i, s in enumerate(bs.SEEDS)
    ]
    original = search._batch_opp_priors_multi
    records = {}

    class Captured(Exception):
        pass

    def capture(**kwargs):
        choices, probs, _, _ = original(**kwargs)
        assert not kwargs["is_preview"] and len(choices) == len(cards) * 2 * n_worlds
        for i, (w, opp, commands, p) in enumerate(
            zip(kwargs["worlds"], kwargs["opp_sides"], choices, probs, strict=True)
        ):
            seat, j = divmod(i, n_worlds)
            seed = cards[seat // 2]["seed"]
            side = SEATS[seat % 2]
            assert side != opp and w.turn == 1 and p is not None
            # The request is from the hypothetical world, never from the live opponent.
            moves = json.loads(w.request(opp))["active"][0]["moves"]
            rows = records.setdefault((seed, side), [])
            assert j == len(rows)
            rows.append([
                (moves[int(c.split()[1]) - 1]["id"], "mega" in c.split(), float(prob))
                for c, prob in zip(commands, p, strict=True)
                if c.startswith("move ")
            ])
        raise Captured

    with (
        patch.object(bs.ev, "search_preview_decisions_batch", bs.fixed_preview),
        patch.object(search, "_batch_opp_priors_multi", capture),
    ):
        try:
            bs.ev._run_crossover_pairs(
                **bs.cm._EVAL_WORKER_CTX, pair_specs=cards, seed=bs.cm.SEARCH_SEED,
                log_progress=False, paired_search_rng=True, keep_team_with_model=True,
            )
        except Captured:
            return records
    raise AssertionError("Opening prior callback missing")


def condition(worlds, mega, priority, *, flat=False):
    """Condition the joint (world, command) mass on the public interruption."""
    mass = Counter()
    for world in worlds:
        available = [(move, p) for move, flag, p in world
                     if (mega is None or flag == mega)
                     and priority[move] <= priority["flipturn"]]
        for move, p in available:
            mass[move] += 1 / len(available) if flat else p
    total = sum(mass.values())
    assert total > 0
    return {move: p / total for move, p in mass.items()}


def score(team, pivot_team, seed, side, command, worlds, priority, uniform):
    """The recorded input is used only to replay a public observation for scoring."""
    opp = "p1" if side == "p2" else "p2"
    teams = {side: pivot_team, opp: team}
    battle = ninjask.Battle(bs.game.pp.DECK, teams["p1"], teams["p2"], seed)
    battle.set_logging(True)
    battle.choose(side, "team 625")
    battle.choose(opp, "team 145")
    battle.choose(side, "move 4")
    battle.choose(opp, command)
    public = battle.log("spectator", 0)
    turn = public[public.index("|turn|1") + 1:]
    if any(line.startswith((f"|move|{opp}a", f"|cant|{opp}a", f"|switch|{opp}a"))
           for line in turn):
        return {"excluded": "already_acted"}
    assert any("|Flip Turn|" in line for line in turn)
    assert battle.needs_choice(side)
    mega = any(line.startswith(f"|-mega|{opp}a") for line in public)
    forecast = condition(worlds, mega, priority)
    marginal = condition(worlds, None, priority)
    by_world = condition(worlds, mega, priority, flat=True)
    # The original post-interrupt belief sets all had the same legal support here.
    assert forecast.keys() == uniform.keys() == marginal.keys()
    cursor = battle.log_len()
    battle.choose(side, "switch 2")
    revealed, = [
        line.split("|")[3] for line in battle.log("spectator", cursor)
        if line.startswith(f"|move|{opp}a")
    ]
    actual = bs.ev.to_id(revealed)
    return {"mega": mega, "forecast": forecast, "ignore_mega": marginal,
            "uniform_world": by_world, "actual": actual}


def summarize(rows, uniform):
    def stats(pairs):
        return {
            "mean_actual_p": mean(p.get(a, 0.0) for p, a in pairs),
            "brier": mean(1 + sum(v * v for v in p.values()) - 2 * p.get(a, 0.0)
                          for p, a in pairs),
        }

    return {
        "n": len(rows),
        "seeds": len({r["seed"] for r in rows}),
        "actual": dict(Counter(r["actual"] for r in rows)),
        "prior": stats([(r["forecast"], r["actual"]) for r in rows]),
        "ignore_mega": stats([(r["ignore_mega"], r["actual"]) for r in rows]),
        "uniform_world": stats([(r["uniform_world"], r["actual"]) for r in rows]),
        "uniform": stats([(uniform, r["actual"]) for r in rows]),
    }


@torch.inference_mode()
def main():
    data = json.loads(bs.BASELINE.read_bytes())
    cfg = bs.setup()
    assert data["config"] == bs.asdict(cfg)
    assert cfg.worlds == 6 and not bs.cm._EVAL_WORKER_CTX["belief_sampler"].set_catalog
    pivot_team = data["foe"]
    assert pivot_team == bs.game.FOE
    predictions = {
        name: forecasts(team, pivot_team, cfg.worlds)
        for name, team in data["teams"].items()
    }
    # Read the saved decisions only after freezing predictions for both variants.
    logs = json.loads((HERE / "turn_search.json").read_bytes())
    fmt = json.loads((bs.game.pp.INPUT / "fmt.json").read_bytes())
    priority = {m["id"]: m.get("priority", 0) for m in fmt["moves"]}
    # This particular opening has the same union across each six-world set.
    # Individual worlds need not include every action.
    support, = {
        frozenset(m for world in worlds for m, _, _ in world
                  if priority[m] <= priority["flipturn"])
        for records in predictions.values() for worlds in records.values()
    }
    assert {support} == {
        frozenset(m for m in w["assumptions"]["foe"][0]["moves"]
                  if priority[m] <= priority["flipturn"])
        for group in logs.values() for w in group["worlds"]
    }
    uniform = {m: 1 / len(support) for m in sorted(support)}
    rows = []
    for name, records in predictions.items():
        chosen = {(d["seed"], d["side"], d["role"]): d["chosen"]
                  for d in logs[name]["decisions"] if d["role"] != "pivot"}
        assert len(chosen) == 2 * len(records)
        for (seed, side), worlds in records.items():
            opp = "p1" if side == "p2" else "p2"
            scores = score(data["teams"][name], pivot_team, seed, side,
                           chosen[seed, opp, "us"], worlds, priority, uniform)
            rows.append({"variant": name, "seed": seed, "side": side,
                         "natural": chosen[seed, side, "foe"] == "move 4", **scores})
    valid = [r for r in rows if "excluded" not in r]
    summary = {
        "all": summarize(valid, uniform),
        "natural": summarize([r for r in valid if r["natural"]], uniform),
        "mega": summarize([r for r in valid if r["mega"]], uniform),
        "no_mega": summarize([r for r in valid if not r["mega"]], uniform),
        **{s: summarize([r for r in valid if r["side"] == s], uniform) for s in SEATS},
        **{name: summarize([r for r in valid if r["variant"] == name], uniform)
           for name in predictions},
    }
    out = {"summary": summary, "uniform": uniform, "excluded": len(rows) - len(valid),
           "opp_temp": cfg.opp_temp, "rows": rows}
    (HERE / "pending_prior.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
