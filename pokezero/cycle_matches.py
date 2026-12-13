"""Run frozen, paired six-world Search cards for team or player evaluation."""

import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed

import torch

from pokezero.cycle_store import digest
from pokezero.eval_search import (
    _EVAL_WORKER_CTX,
    _eval_worker_init,
    _run_crossover_pairs,
)
from pokezero.search import SearchConfig, validate_preview_anchor

WAVE_GAMES = 32
TURN_LIMIT = 120
SEARCH_SEED = 91763  # Same policy streams as the frozen screening runs.


def search_config(worlds):
    light = worlds < 6
    return SearchConfig(
        ply=1,
        worlds=worlds,
        preview_worlds=worlds,
        preview_search=True,
        preview_max_me=4 if light else 8,
        preview_max_opp=4 if light else 8,
        settle_turns=2 if light else 4,
        samples_per_pair=1,
        max_me_actions=8,
        max_opp_actions=4,
        me_kl=0.08,
        opp_kl=0.50,
        opp_temp=0.5,
        use_belief=True,
        belief_temp=0.8,
        preview_rollout_temp=0.25,
        preview_crn=True,
        sample_foe_brought=True,
        use_belief_filter=True,
        search_force_switch=True,
        use_preview_brought_prior=False,
    )


def _resolve_leaf_eval_chunk_size(cfg_val: int, n_workers: int) -> int:
    if int(cfg_val) > 0:
        return max(256, int(cfg_val))
    if int(n_workers) <= 1:
        return 8192
    if int(n_workers) <= 4:
        return 4096
    return 2048


def _schedule(files, spec):
    if spec["worlds"] != 6 or not spec["cards"]:
        raise ValueError("Expected a nonempty six-world schedule")
    anchors = spec.get("anchors", {})
    if "anchors" in spec:
        if spec["phase"] != "screen" or not isinstance(anchors, dict):
            raise ValueError("Preview anchors are only for candidate screening")
        if not anchors.keys() <= {a for a, _, _ in spec["cards"]}:
            raise ValueError("Unknown anchor candidate")
        for slots in anchors.values():
            validate_preview_anchor(slots)
    for key in ("player", "format_json", "embeddings"):
        if digest(files[key]) != spec["hashes"].get(key):
            raise ValueError(f"Unexpected {key} digest")
    cards = []
    for i, (left, right, seed) in enumerate(spec["cards"]):
        if type(seed) is not int or not 0 <= seed < 2**31:
            raise ValueError(f"Invalid battle seed for card {i}")
        teams = spec["teams"]
        if not teams.get(left) or not teams.get(right):
            raise ValueError(f"Missing team for card {i}")
        cards.append(
            {
                "pair_id": i,
                "bucket": spec["phase"],
                "t1": teams[left],
                "t2": teams[right],
                "seed": seed,
            }
        )
        if left in anchors:
            cards[-1]["preview_anchor"] = anchors[left]
    return cards


def _records(cards, scores, stats, games, previews):
    expected = {(c["pair_id"], leg) for c in cards for leg in (0, 1)}
    if set(stats) != {"A", "B"} or any(
        side["games"] != len(expected)
        or side["pv_searched"] != len(expected)
        or side["bt_searched"] <= 0
        for side in stats.values()
    ):
        raise RuntimeError("Incomplete six-world Search")

    def index(rows):
        result = {(r["pair_id"], r["leg"]): r for r in rows}
        if len(rows) != len(expected) or result.keys() != expected:
            raise RuntimeError("Duplicate or missing crossover leg")
        return result

    outcomes = index(games)
    players = [index(trace) for trace in previews]
    records = []
    for card in cards:
        pid = card["pair_id"]
        pair = scores.get(pid, [])
        if len(pair) != 2:
            raise RuntimeError(f"Incomplete scores for card {pid}")
        completed = []
        for leg, seat in enumerate(("p1", "p2")):
            g = outcomes[pid, leg]
            if (
                g["seed"] != card["seed"]
                or not g["completed"]
                and g["turns"] < TURN_LIMIT
            ):
                raise RuntimeError(
                    f"Unexpected battle stop or seed for card {pid}, leg {leg}"
                )
            winner = g["winner_side"]
            if winner not in (None, "p1", "p2") or (
                not g["completed"] and winner is not None
            ):
                raise RuntimeError("Invalid terminal state")
            if pair[leg] != (0.5 if winner is None else float(winner == seat)):
                raise RuntimeError("Unexpected model A score")
            completed.append(g["completed"])
        brought = [[rows[pid, leg]["slots"] for leg in (0, 1)] for rows in players]
        if any(
            len(s) != 3 or len(set(s)) != 3 or not set(s) <= set(range(6))
            for player in brought
            for s in player
        ):
            raise RuntimeError("Invalid preview selection")
        records.append(
            {
                "id": pid,
                "seed": card["seed"],
                "scores": pair,
                "brought": brought,
                "completed": completed,
            }
        )
        if "preview_anchor" in card:
            added = [players[0][pid, leg].get("anchor_added") for leg in (0, 1)]
            if not all(type(flag) is bool for flag in added):
                raise RuntimeError("Missing anchor trace")
            records[-1]["anchor_added"] = added
    return records


@torch.inference_mode()
def _run_batch(cards, keep_team):
    left, right, games = [], [], []
    scores, _, stats = _run_crossover_pairs(
        **_EVAL_WORKER_CTX,
        pair_specs=cards,
        seed=SEARCH_SEED,
        log_progress=False,
        paired_search_rng=True,
        keep_team_with_model=keep_team,
        preview_trace=left,
        opponent_preview_trace=right,
        game_trace=games,
    )
    records = _records(cards, scores, stats, games, (left, right))
    if _EVAL_WORKER_CTX["device"].type == "cuda":
        torch.cuda.empty_cache()
    return records


def battle(files, spec, *, device, workers, challenger=None, keep_team_with_model=False) -> list[dict]:
    """Return two model-A scores per input card and brought[model][leg][slot].

    With one player the teams swap seats and A always pilots the left team.
    By default a challenger pilots the left then the right team. With
    keep_team_with_model it pilots the left team in both seats instead.
    """
    if type(workers) is not int or workers < 1:
        raise ValueError("Expected positive worker count")
    if "anchors" in spec and challenger is not None:
        raise ValueError("Preview anchors are unavailable in player trials")
    cards = _schedule(files, spec)
    workers = min(workers, len(cards))
    cfg = search_config(6)
    cfg.leaf_eval_chunk_size = _resolve_leaf_eval_chunk_size(0, workers)
    init = {
        "model_a_path": str(files["player"] if challenger is None else challenger),
        "model_b_path": str(files["player"]),
        "format_json": str(files["format_json"]),
        "embeddings_path": str(files["embeddings"]),
        "device_str": str(device),
        "rayon_threads": 2,
        "search_cfg": cfg,
        "train_teams": [],
        "use_set_catalog": False,
        "wave_games": WAVE_GAMES,
        "turn_limit": TURN_LIMIT,
        "play_temp": 0.0,
    }
    keep_team = challenger is None or keep_team_with_model
    size = min(WAVE_GAMES // 2, (len(cards) + workers - 1) // workers)
    result = []
    with ProcessPoolExecutor(
        workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_eval_worker_init,
        initargs=(init,),
    ) as pool:
        tasks = [
            pool.submit(_run_batch, cards[i : i + size], keep_team)
            for i in range(0, len(cards), size)
        ]
        for task in as_completed(tasks):
            result.extend(task.result())
            print(
                spec["phase"], 2 * len(result), "/", 2 * len(cards), "games", flush=True
            )
    return sorted(result, key=lambda row: row["id"])
