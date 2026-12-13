"""Unit tests for Reg M-D deductions in pokezero/belief_filter.py."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ninjask
import numpy as np

from pokezero.belief_filter import FormatBeliefIndex, OpponentBeliefFilter, SetParticle
from pokezero.catalog import build_catalog, load_format_json


def _make_filter(
    fmt_json: Path,
    own_team: str,
    foe_species: str = "Garchomp",
    custom_particles: list[SetParticle] | None = None,
    preferred_ability: str | None = None,
) -> tuple[OpponentBeliefFilter, ninjask.Tracker]:
    dex = ninjask.Dex.load(str(fmt_json))
    fmt_data = load_format_json(fmt_json)
    catalog = build_catalog(fmt_data)
    fmt_idx = FormatBeliefIndex(fmt_data, catalog)
    bf = OpponentBeliefFilter(
        side="p1",
        dex=dex,
        format_index=fmt_idx,
        own_packed_team=own_team,
    )
    tracker = ninjask.Tracker(dex, "p1")
    lines = [
        "|player|p1|P1|",
        "|player|p2|P2|",
        "|gametype|singles",
        "|teamsize|p1|3",
        "|teamsize|p2|3",
        "|clearpoke",
        "|poke|p1|Alakazam, L50, F|",
        "|poke|p1|Lucario, L50, M|",
        "|poke|p1|Sylveon, L50, F|",
        f"|poke|p2|{foe_species}, L50, M|",
        "|poke|p2|Gengar, L50, M|",
        "|poke|p2|Tyranitar, L50, M|",
        "|teampreview|3",
    ]
    tracker.feed(lines)
    foe_sp_cat = fmt_idx.sp_id_to_cat[foe_species.lower().replace("-", "")]
    ids_row = np.zeros((12, 1), dtype=np.int64)
    ids_row[6, 0] = foe_sp_cat
    ids_row[7, 0] = fmt_idx.sp_id_to_cat["gengar"]
    belief_logits = None
    if preferred_ability is not None:
        move_logits = np.zeros((6, len(fmt_idx.move_ids)))
        item_logits = np.zeros((6, len(fmt_idx.item_ids)))
        ability_logits = np.zeros((6, len(fmt_idx.ability_ids)))
        ability_logits[0, fmt_idx.ab_id_to_cat[preferred_ability]] = 12.0
        belief_logits = (move_logits, item_logits, ability_logits)
    bf.init_from_preview(ids_row, belief_logits)

    # Ensure particles include the target Reg M-D items to test exclusion cleanly
    if custom_particles is not None:
        bf.particles[0] = list(custom_particles)
        uniq_items = sorted({p.item for p in bf.particles[0]})
        uniq_abs = sorted({p.ability for p in bf.particles[0]})
        bf.item_priors[0] = {it: 1.0 / len(uniq_items) for it in uniq_items}
        bf.ability_priors[0] = {ab: 1.0 / len(uniq_abs) for ab in uniq_abs}
    elif preferred_ability is None:
        bf.particles[0] = [
            SetParticle(item="choicescarf", ability="roughskin", nature="Jolly", evs=(0, 32, 0, 0, 2, 32), spread_tag="fast_max"),
            SetParticle(item="choiceband", ability="roughskin", nature="Adamant", evs=(0, 32, 0, 0, 2, 32), spread_tag="bulky_off"),
            SetParticle(item="choicespecs", ability="roughskin", nature="Modest", evs=(0, 0, 0, 32, 2, 32), spread_tag="midspe_off"),
            SetParticle(item="assaultvest", ability="roughskin", nature="Adamant", evs=(32, 32, 0, 0, 2, 0), spread_tag="bulky_off"),
            SetParticle(item="lifeorb", ability="roughskin", nature="Jolly", evs=(0, 32, 0, 0, 2, 32), spread_tag="fast_max"),
            SetParticle(item="mirrorherb", ability="roughskin", nature="Jolly", evs=(0, 32, 0, 0, 2, 32), spread_tag="fast_max"),
            SetParticle(item="weaknesspolicy", ability="roughskin", nature="Adamant", evs=(32, 32, 0, 0, 2, 0), spread_tag="bulky_off"),
            SetParticle(item="flameorb", ability="roughskin", nature="Jolly", evs=(0, 32, 0, 0, 2, 32), spread_tag="fast_max"),
            SetParticle(item="toxicorb", ability="roughskin", nature="Jolly", evs=(0, 32, 0, 0, 2, 32), spread_tag="fast_max"),
            SetParticle(item="adrenalineorb", ability="roughskin", nature="Jolly", evs=(0, 32, 0, 0, 2, 32), spread_tag="fast_max"),
        ]
        bf.item_priors[0] = {p.item: 0.1 for p in bf.particles[0]}
    if custom_particles is not None or preferred_ability is None:
        bf.log_w[0] = np.zeros(len(bf.particles[0]), dtype=np.float64)
        bf._normalize_slot_inplace(0)
    bf.observe_lines(
        tracker,
        [
            "|start",
            "|switch|p1a: Alakazam|Alakazam, L50, F|100/100",
            f"|switch|p2a: {foe_species}|{foe_species}, L50, M|100/100",
            "|turn|1",
        ],
    )
    return bf, tracker


def main() -> None:
    fmt_json = ROOT / "artifacts" / "gen9championsbssregmd.json"
    assert fmt_json.is_file(), f"Missing {fmt_json}"
    own_team = "]".join(
        [
            "Alakazam|||Inner Focus|Psychic,Protect|Timid|||||50|",
            "Lucario|||Inner Focus|Protect,Close Combat|Jolly|||||50|",
            "Sylveon|||Pixilate|Hyper Voice,Protect|Modest|||||50|",
        ]
    )

    # 1. Two distinct moves exclude choicescarf, choiceband, and choicespecs (and survive rejuvenation)
    bf, tr = _make_filter(fmt_json, own_team)
    bf.observe_lines(tr, ["|move|p2a: Garchomp|Dragon Claw|p1a: Alakazam", "|turn|2", "|move|p2a: Garchomp|Earthquake|p1a: Alakazam"])
    assert bf.non_choice[0]
    items_after_2_moves = {p.item for p in bf.particles[0]}
    assert not (items_after_2_moves & {"choicescarf", "choiceband", "choicespecs"}), items_after_2_moves
    assert "assaultvest" in items_after_2_moves
    bf._rejuvenate_slot(0)
    items_after_rejuv = {p.item for p in bf.particles[0]}
    assert not (items_after_rejuv & {"choicescarf", "choiceband", "choicespecs"}), items_after_rejuv

    # 2. Status move excludes assaultvest (and survives rejuvenation)
    bf2, tr2 = _make_filter(fmt_json, own_team)
    bf2.observe_lines(tr2, ["|move|p2a: Garchomp|Swords Dance|p2a: Garchomp"])
    assert bf2.used_status_move[0]
    items_after_status = {p.item for p in bf2.particles[0]}
    assert "assaultvest" not in items_after_status, items_after_status
    assert "choiceband" in items_after_status
    bf2._rejuvenate_slot(0)
    assert "assaultvest" not in {p.item for p in bf2.particles[0]}

    # 3. Under Magic Room, Status move does NOT exclude assaultvest
    bf_mr, tr_mr = _make_filter(fmt_json, own_team)
    bf_mr.observe_lines(
        tr_mr,
        [
            "|-fieldstart|move: Magic Room|[of] p1a: Alakazam",
            "|move|p2a: Garchomp|Swords Dance|p2a: Garchomp",
        ],
    )
    assert not bf_mr.used_status_move[0]
    assert "assaultvest" in {p.item for p in bf_mr.particles[0]}

    # 4. Flame Orb & Toxic Orb locked via |-status|...|[from] item: ...
    bf_f, tr_f = _make_filter(fmt_json, own_team)
    bf_f.observe_lines(tr_f, ["|-status|p2a: Garchomp|brn|[from] item: Flame Orb"])
    assert bf_f.orig_item[0] == "flameorb"
    assert {p.item for p in bf_f.particles[0]} == {"flameorb"}

    bf_t, tr_t = _make_filter(fmt_json, own_team)
    bf_t.observe_lines(tr_t, ["|-status|p2a: Garchomp|tox|[from] item: Toxic Orb"])
    assert bf_t.orig_item[0] == "toxicorb"
    assert {p.item for p in bf_t.particles[0]} == {"toxicorb"}

    # 5. Mirror Herb / Weakness Policy / Adrenaline Orb locked via |-enditem|
    for item_name, item_id in [
        ("Mirror Herb", "mirrorherb"),
        ("Weakness Policy", "weaknesspolicy"),
        ("Adrenaline Orb", "adrenalineorb"),
    ]:
        bf_i, tr_i = _make_filter(fmt_json, own_team)
        bf_i.observe_lines(tr_i, [f"|-enditem|p2a: Garchomp|{item_name}"])
        assert bf_i.orig_item[0] == item_id
        assert {p.item for p in bf_i.particles[0]} == {item_id}

    # 6. Doodle / ability replacement preserves original ability rather than copied ability
    grafaiai_parts = [
        SetParticle(item="focussash", ability=ab, nature="Jolly", evs=(0, 32, 0, 0, 2, 32), spread_tag="fast_max")
        for ab in ("prankster", "unburden", "poisontouch")
    ]
    # 6a. Ninjask protocol format: NEW|OLD|[from] move: Doodle
    bf_d1, tr_d1 = _make_filter(fmt_json, own_team, foe_species="Grafaiai", custom_particles=grafaiai_parts)
    bf_d1.observe_lines(
        tr_d1,
        [
            "|move|p2a: Grafaiai|Doodle|p1a: Alakazam",
            "|-ability|p2a: Grafaiai|Inner Focus|Prankster|[from] move: Doodle",
        ],
    )
    assert bf_d1.revealed_ability[0] == "prankster", bf_d1.revealed_ability[0]
    assert {p.ability for p in bf_d1.particles[0]} == {"prankster"}
    assert bf_d1.ability_swapped[0] is True
    # Subsequent copied ability triggers or further swaps while on field must NOT clobber original
    bf_d1.observe_lines(
        tr_d1,
        [
            "|-ability|p2a: Grafaiai|Inner Focus",
            "|-ability|p2a: Grafaiai|Insomnia|Inner Focus|[from] move: Worry Seed",
        ],
    )
    assert bf_d1.revealed_ability[0] == "prankster"
    assert {p.ability for p in bf_d1.particles[0]} == {"prankster"}
    # Switching out resets ability_swapped for that mon
    bf_d1.observe_lines(tr_d1, ["|switch|p2a: Gengar|Gengar, L50, M|100/100"])
    assert bf_d1.ability_swapped[0] is False

    # 6b. Showdown protocol format without OldAb: NEW|[from] move: Doodle
    bf_d2, tr_d2 = _make_filter(fmt_json, own_team, foe_species="Grafaiai", custom_particles=grafaiai_parts)
    bf_d2.observe_lines(
        tr_d2,
        [
            "|move|p2a: Grafaiai|Doodle|p1a: Alakazam",
            "|-ability|p2a: Grafaiai|Inner Focus|[from] move: Doodle",
            "|-ability|p2a: Grafaiai|Inner Focus",
        ],
    )
    assert bf_d2.revealed_ability[0] is None, bf_d2.revealed_ability[0]
    assert bf_d2.ability_swapped[0] is True
    assert {p.ability for p in bf_d2.particles[0]} == {"prankster", "unburden", "poisontouch"}
    bf_d2.observe_lines(
        tr_d2,
        [
            "|switch|p2a: Gengar|Gengar, L50, M|100/100",
            "|switch|p2a: Grafaiai|Grafaiai, L50, M|100/100",
        ],
    )
    assert bf_d2.ability_swapped[0] is False
    bf_d2.observe_lines(tr_d2, ["|-ability|p2a: Grafaiai|Prankster"])
    assert bf_d2.revealed_ability[0] == "prankster"

    # 6c. Mummy, Skill Swap, and Trace
    bf_m, tr_m = _make_filter(fmt_json, own_team, foe_species="Grafaiai", custom_particles=grafaiai_parts)
    bf_m.observe_lines(tr_m, ["|-activate|p1a: Alakazam|ability: Mummy|p2a: Grafaiai|[ability] Prankster"])
    assert bf_m.revealed_ability[0] == "prankster"
    assert bf_m.ability_swapped[0] is True

    bf_ss, tr_ss = _make_filter(fmt_json, own_team, foe_species="Grafaiai", custom_particles=grafaiai_parts)
    bf_ss.observe_lines(tr_ss, ["|-activate|p1a: Alakazam|Skill Swap|Prankster|Inner Focus|[of] p2a: Grafaiai"])
    assert bf_ss.revealed_ability[0] == "prankster"
    assert bf_ss.ability_swapped[0] is True

    bf_tr, tr_tr = _make_filter(fmt_json, own_team)
    bf_tr.observe_lines(tr_tr, ["|-ability|p1a: Alakazam|Rough Skin|Trace|[from] ability: Trace|[of] p2a: Garchomp"])
    assert bf_tr.revealed_ability[0] == "roughskin"

    # 7. Unrevealed Klutz + Assault Vest survives Status move exclusion (and rejuvenation)
    lopunny_parts = [
        SetParticle(item=it, ability=ab, nature="Jolly", evs=(0, 32, 0, 0, 2, 32), spread_tag="fast_max")
        for it in ("assaultvest", "lifeorb")
        for ab in ("cutecharm", "klutz", "limber")
    ]
    bf_kl, tr_kl = _make_filter(fmt_json, own_team, foe_species="Lopunny", custom_particles=lopunny_parts)
    bf_kl.observe_lines(tr_kl, ["|move|p2a: Lopunny|Protect|p2a: Lopunny"])
    pairs_after = {(p.item, p.ability) for p in bf_kl.particles[0]}
    assert ("assaultvest", "klutz") in pairs_after, pairs_after
    assert ("assaultvest", "cutecharm") not in pairs_after, pairs_after
    assert ("assaultvest", "limber") not in pairs_after, pairs_after
    assert all((("lifeorb", ab) in pairs_after) for ab in ("cutecharm", "klutz", "limber"))

    bf_kl._rejuvenate_slot(0)
    pairs_rejuv = {(p.item, p.ability) for p in bf_kl.particles[0]}
    assert ("assaultvest", "klutz") in pairs_rejuv, pairs_rejuv
    assert ("assaultvest", "cutecharm") not in pairs_rejuv, pairs_rejuv
    assert ("assaultvest", "limber") not in pairs_rejuv, pairs_rejuv

    bf_kl.observe_lines(tr_kl, ["|-enditem|p2a: Lopunny|Assault Vest"])
    assert {(p.item, p.ability) for p in bf_kl.particles[0]} == {("assaultvest", "klutz")}

    # A confident preview prediction must not discard the Klutz exception.
    protect = "|move|p2a: Lopunny|Protect|p2a: Lopunny"
    vest_revealed = "|-item|p2a: Lopunny|Assault Vest"
    for evidence in ([protect, vest_revealed], [vest_revealed, protect]):
        bf_low, tr_low = _make_filter(fmt_json, own_team, "Lopunny", preferred_ability="cutecharm")
        assert bf_low.ability_priors[0]["cutecharm"] > 0.99
        bf_low.observe_lines(tr_low, evidence)
        assert bf_low.orig_item[0] == "assaultvest"
        pairs_low = {(p.item, p.ability) for p in bf_low.particles[0]}
        assert pairs_low == {("assaultvest", "klutz")}, pairs_low

    # 7b. Under Gastro Acid, even Klutz cannot use Status moves with Assault Vest
    bf_ga, tr_ga = _make_filter(fmt_json, own_team, foe_species="Lopunny", custom_particles=lopunny_parts)
    bf_ga.observe_lines(tr_ga, ["|-endability|p2a: Lopunny", "|move|p2a: Lopunny|Protect|p2a: Lopunny"])
    assert bf_ga.used_status_move_no_klutz[0] is True
    assert "assaultvest" not in {p.item for p in bf_ga.particles[0]}
    bf_ga._rejuvenate_slot(0)
    assert "assaultvest" not in {p.item for p in bf_ga.particles[0]}

    # 7c. Under Embargo, Status moves do not exclude Assault Vest for any ability
    bf_em, tr_em = _make_filter(fmt_json, own_team, foe_species="Lopunny", custom_particles=lopunny_parts)
    bf_em.observe_lines(tr_em, ["|-start|p2a: Lopunny|Embargo", "|move|p2a: Lopunny|Protect|p2a: Lopunny"])
    assert {(p.item, p.ability) for p in bf_em.particles[0]} == set((p.item, p.ability) for p in lopunny_parts)

    # 7d. Swapped to non-Klutz ability (Inner Focus via Doodle) then Protect -> Assault Vest excluded even if base was Klutz
    bf_sw, tr_sw = _make_filter(fmt_json, own_team, foe_species="Lopunny", custom_particles=lopunny_parts)
    bf_sw.observe_lines(
        tr_sw,
        [
            "|-ability|p2a: Lopunny|Inner Focus|[from] move: Doodle",
            "|move|p2a: Lopunny|Protect|p2a: Lopunny",
        ],
    )
    assert bf_sw.used_status_move_no_klutz[0] is True
    assert "assaultvest" not in {p.item for p in bf_sw.particles[0]}

    print("PASS test_belief_filter_regmd.py")


if __name__ == "__main__":
    main()
