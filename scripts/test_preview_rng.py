"""Exercise fixed-seed Search through real Cycle 02 preview, play and crossover."""

from dataclasses import replace
from pathlib import Path
import unittest

import ninjask
import numpy as np
import torch

from pokezero.belief_filter import FormatBeliefIndex
from pokezero.catalog import build_catalog, load_format_json
from pokezero.cycle_matches import search_config
from pokezero.eval_search import _run_crossover_pairs
from pokezero.model import load_checkpoint, model_obs_version
from pokezero.search import BeliefSampler, _preview_policy_uniforms
from pokezero.search_distill import collect_search_distill_data


class PreviewRngTests(unittest.TestCase):
    def test_draw_addressed_by_seed_seat_and_decision(self):
        seeds = np.array([42, 42, 42, 43], dtype=np.uint64)
        seats = np.array([0, 1, 0, 0])
        counts = np.array([4, 4, 5, 4], dtype=np.uint64)
        expected = _preview_policy_uniforms(seeds, seats, counts)
        self.assertEqual(len(set(expected)), 4)
        perm = [2, 0, 3, 1, 0]
        np.testing.assert_array_equal(_preview_policy_uniforms(seeds[perm], seats[perm], counts[perm]), expected[perm])

    def load_cycle02(self):
        root = Path(__file__).resolve().parents[1]
        cycle = root / "artifacts/phase4/cycle02"
        player = cycle / "player/gen_02/distilled.pt"
        embeddings = root / "experiments/cycle03/inputs/target.npz"
        fmt_path = root / "artifacts/gen9championsbssregmd.json"
        teams_path = cycle / "psro/evolved_teams.txt"
        if not all(p.is_file() for p in (player, embeddings, fmt_path, teams_path)):
            self.skipTest("Needs the local Cycle 02 checkpoint, format and team pool")
        teams = teams_path.read_text(encoding="utf-8").splitlines()
        fmt = load_format_json(fmt_path)
        dex = ninjask.Dex.load(str(fmt_path))
        net, _ = load_checkpoint(player, map_location="cpu", npz_path=embeddings)
        net.eval()
        return fmt, teams, dex, net

    def test_crossover_reorder_and_replay(self):
        fmt, teams, dex, net = self.load_cycle02()
        catalog = build_catalog(fmt)
        cfg = replace(search_config(2), preview_max_me=3, preview_max_opp=2, preview_rollout_turns=35)
        cards = [dict(pair_id=i, bucket="probe", seed=919+i, t1=teams[i], t2=teams[i+1]) for i in (0, 1)]
        with torch.inference_mode():
            tables = net.compute_entity_tables()
            common = dict(model_a=net, model_b=net, tables_a=tables, tables_b=tables,
                          obs_v_a=model_obs_version(net), obs_v_b=model_obs_version(net),
                          cfg_a=cfg, cfg_b=cfg, catalog=catalog,
                          belief_sampler=BeliefSampler(catalog, fmt), fmt_belief_idx=FormatBeliefIndex(fmt, catalog),
                          dex=dex, device=torch.device("cpu"), turn_limit=100, seed=425, log_progress=False,
                          paired_search_rng=True, keep_team_with_model=True)
            def run(schedule, wave):
                trace_a, trace_b = [], []
                scores, _, stats = _run_crossover_pairs(pair_specs=schedule, wave_games=wave,
                    preview_trace=trace_a, opponent_preview_trace=trace_b, **common)
                for side in stats.values():
                    self.assertEqual(side["pv_searched"], 2 * len(schedule))
                    self.assertGreater(side["bt_searched"], 0)
                traces = [{(r["pair_id"],r["leg"]):r["slots"] for r in rows} for rows in (trace_a,trace_b)]
                for trace in traces:
                    self.assertEqual(len(trace), 2 * len(schedule))
                return scores, traces
            scores, traces = run(cards, 4)
            new_scores, new_traces = run(cards[::-1], 2)
            self.assertEqual(scores, new_scores)
            self.assertEqual(traces, new_traces)

    def test_teacher_collection_wave_size(self):
        fmt, teams, dex, net = self.load_cycle02()
        cfg = replace(search_config(2), preview_worlds=1, preview_max_me=2, preview_max_opp=2,
                      preview_rollout_turns=25)
        def collect(wave_size):
            buffer, stats = collect_search_distill_data(
                teacher_model=net, battle_cls=ninjask.Battle, batch_cls=ninjask.Batch,
                tracker_cls=ninjask.Tracker, dex=dex, device=torch.device("cpu"), format_data=fmt,
                search_cfg=cfg, n_games=2, turn_limit=5, seed=872, human_teams=[], ai_teams=teams,
                human_anchor_ratio=0., opponent_search_ratio=0., play_temp=0.35, log_every=0,
                parallel_games=wave_size)
            self.assertGreater(stats["searched_steps"], 0)
            return buffer
        serial, batched = collect(1), collect(2)
        for attr in ("ids", "action_meta", "search_top1", "value_target"):
            np.testing.assert_allclose(getattr(serial, attr), getattr(batched, attr), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
