"""Turn calibrated observations into Poke-Zero inputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .battle import BattleState, STATUS
from .vision import Lexicon


FORMAT = "gen9championsbssregmc"
TABLES = {"species": "species", "move": "moves", "item": "items", "ability": "abilities"}


class Analysis:
    def __init__(self, data: Path, *, checkpoint: Path | None = None):
        self.data = data
        self.checkpoint = checkpoint if checkpoint is not None else data / "ema_best.pt"
        self.rules = None
        self.dex = None
        self.model = None
        self.error = ""
        self.lexicon = Lexicon({"status": status_names()})
        try:
            self.load()
        except (ImportError, OSError, RuntimeError, ValueError, KeyError) as error:
            self.error = str(error)

    def load(self):
        import ninjask
        from ninjask.format import FormatSpec
        from pokezero.model import load_checkpoint

        path = self.data / f"{FORMAT}.json"
        with path.open(encoding="utf-8") as file:
            self.rules = FormatSpec(json.load(file))
        if self.rules.id != FORMAT or self.rules.game_type != "singles" or self.rules.picked_team_size != 3:
            raise ValueError("M-Cのシングル形式JSONを指定してください")
        self.dex = ninjask.Dex.load(str(path))
        names = self.data / "names-ja.json"
        overrides = self.data / "aliases-ja.json"
        lexicon = json.loads(names.read_text(encoding="utf-8")) if names.is_file() else {}
        if overrides.is_file():
            for kind, table in json.loads(overrides.read_text(encoding="utf-8")).items():
                lexicon.setdefault(kind, {}).update(table)
        entries = {kind: {sid: list(dict.fromkeys([*lexicon.get(kind, {}).get(sid, []), entry["name"]]))
                          for sid, entry in getattr(self.rules, dataset).items()}
                   for kind, dataset in TABLES.items()}
        entries["status"] = status_names()
        self.lexicon = Lexicon(entries)
        self.load_model(load_checkpoint)

    def load_model(self, load_checkpoint):
        import torch
        from pokezero.catalog import SPECIAL_COUNTS

        tables_path = self.data / f"pokezero-embeddings-{FORMAT}.npz"
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        model, _ = load_checkpoint(self.checkpoint)
        encoders = {"species": model.species_enc, "move": model.move_enc,
                    "item": model.item_enc, "ability": model.ability_enc}
        with np.load(tables_path, allow_pickle=False) as tables:
            if str(tables["format_id"].item()) != FORMAT:
                raise ValueError("モデルの形式がM-Cと一致しません")
            for kind, dataset in TABLES.items():
                ids = tables[f"{kind}_ids"].tolist()
                expected = getattr(self.dex, f"{kind}_ids")()
                if ids[SPECIAL_COUNTS[kind]:] != expected or len(ids) != encoders[kind].num_entities:
                    raise ValueError(f"モデルと対戦データのID順が一致しません ({dataset})")
                if not np.array_equal(tables[f"{kind}_stats"], encoders[kind].stats.numpy()):
                    raise ValueError(f"学習時の特徴量とID表が一致しません ({dataset})")
                if encoders[kind].text_emb is not None and not np.array_equal(
                    tables[f"{kind}_embeddings"], encoders[kind].text_emb.numpy()
                ):
                    raise ValueError(f"学習時の埋め込みとID表が一致しません ({dataset})")
        self.model = model.eval()

    def parse_team(self, paste):
        from pokezero.teams import parse_packed_team, parse_showdown_paste, serialize_packed_team

        if self.dex is None:
            raise ValueError(self.error or "形式データを読み込めません")
        if len(paste.splitlines()) == 1 and "|" in paste:
            team = parse_packed_team(paste)
        else:
            team = parse_showdown_paste(paste, self.rules.raw)
        if len(team) != 6 or len({mon.species for mon in team}) != 6:
            raise ValueError("異なる種族の6体を登録してください")
        if (problems := self.dex.team_problems(serialize_packed_team(team))):
            raise ValueError(" / ".join(problems[:5]))
        return team

    def state(self, team):
        return BattleState(self.rules, team, self.lexicon)

    def tracker(self, state, *, include_live_request=True):
        import ninjask

        tracker = ninjask.Tracker(self.dex, "p1")
        tracker.feed([f"|poke|p2|{state.species_name(sid)}, L50" for sid in state.foe_preview if sid])
        tracker.feed_request(state.request(True))
        if state.scene != "preview":
            tracker.feed(["|teamsize|p1|3", "|teamsize|p2|3", *state.lines])
            if include_live_request:
                view = json.loads(tracker.view())["sides"][0]["pokemon"]
                tracker.feed_request(state.request(False, {mon["species"]: mon for mon in view if mon["species"]}))
        return tracker

    def rank(self, state, choices):
        ranking = self.rank_choices(
            self.tracker(state), choices, preview=state.scene == "preview", forced=state.forced_switch()
        )
        return [self.describe(state, choices[i]) for i in ranking[:3]]

    def rank_choices(self, tracker, choices, *, preview=False, forced=False):
        import torch
        from pokezero.model import encode_tracker_observed_obs, model_obs_version

        obs_v = model_obs_version(self.model)
        ids_np, mons_np, glob_np, meta_np, calc_np = encode_tracker_observed_obs(
            tracker,
            choices,
            is_preview=preview,
            is_force_switch=forced,
            obs_version=obs_v,
            include_calc=True,
        )

        count = len(choices)
        with torch.inference_mode():
            _, _, logits = self.model(
                ids=torch.from_numpy(ids_np).unsqueeze(0).long(),
                mon_feat=torch.from_numpy(mons_np).unsqueeze(0),
                global_feat=torch.from_numpy(glob_np).unsqueeze(0),
                action_meta=torch.from_numpy(meta_np).long(),
                action_calc=torch.from_numpy(calc_np),
                group_idx=torch.zeros(count, dtype=torch.long),
                cand_len=torch.tensor([count]),
            )
        flat = logits.reshape(-1)[:count].tolist()
        return sorted(range(count), key=flat.__getitem__, reverse=True)

    def describe(self, state, choice):
        kind, positions, mega = choice
        if kind == "team":
            labels = [self.lexicon.label("species", state.team[i].species) for i in positions]
            return {"kind": "選出", "label": labels[0], "detail": "控え " + "・".join(labels[1:])}
        if kind == "switch":
            species = state.own_order()[positions[0]]
            return {"kind": "交代", "label": self.lexicon.label("species", species)}
        if kind == "struggle":
            move = "struggle"
        else:
            species = state.team_member(state.active["own"])
            move = state.team_by_species[species].moves[positions[0]]
        row = next((i for i, (identifier, enabled, _) in state.moves.items() if identifier == move and enabled), None)
        result = {"kind": "メガシンカ＋技" if mega else "技", "label": self.lexicon.label("move", move)}
        if state.scene == "moves" and row is not None:
            result["detail"] = f"技欄の上から{row}番目"
        return result


def status_names():
    entries = {"none": ["なし", "正常"]}
    for name, code in STATUS.items():
        entries.setdefault(code, []).append(name)
    return entries
