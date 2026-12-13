"""Build matched one/two-slot proposals for an offline test. No fitting or ranking."""

import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from pokezero.cycle_candidates import _check_roster, _legal, _sets
from pokezero.direct_draft import _load
from review.partner_probe import INPUT, proposals

OUT = Path("review/innovation_candidates.json")
HISTORY = Path("artifacts/phase4/league_cycle/runs/003/prepared/plan.json")
SEED = 73000
COUNT = 60
CORE = [3, 4, 6]
RESERVE = [1, 2, 5]


def lineup(members, lead):
    return str(lead) + "".join(str(k) for k in sorted(members) if k != lead)


@torch.inference_mode()
def generate():
    torch.set_num_threads(2)
    rng = np.random.default_rng(SEED)
    parent = proposals()["bellibolt"]
    original = _sets(parent)
    files = {"format_json": INPUT / "fmt.json", "embeddings": INPUT / "target.npz"}
    index, model = _load([parent], files, INPUT / "drafter.pt", "cpu")
    base = index.helper.base_species_key
    species = {base(s[0]) for s in original}
    forms = defaultdict(list)
    for sid in index.legal_species:
        if base(sid) not in species:
            forms[base(sid)].append(sid)
    anchors = [
        str(rng.choice(sorted(forms[k])))
        for k in rng.permutation(sorted(forms))[:COUNT]
    ]
    past = json.loads(HISTORY.read_bytes())
    bank = {s for t in past["pool"] + past["history"] for s in _sets(t)}
    assert len(bank) == 3321
    moves = {(s[0], s[3]) for s in bank}
    device = torch.device("cpu")
    tables = model.precompute_draft_tables(index, device)
    meta = model.encode_team_summary(past["history"], index, model.sp_enc())
    seen = {tuple(sorted(original))}
    output = {}
    # Balance all three lead roles and pair D/E by a fully identical anchor set.
    positions = [list(map(int, rng.permutation(CORE))) for _ in range(COUNT)]
    for arm in "CDE":
        result = [None] * COUNT
        output[arm] = result
        tasks = []
        for i in range(COUNT):
            _, b, c = positions[i]
            first, second = RESERVE[i % 3], RESERVE[(i + 1) % 3]
            inherited = output["D"][i]["packed"] if arm == "E" else parent
            slot = {"C": CORE[i % 3], "D": first, "E": second}[arm]
            trio = {
                "C": [slot, *[k for k in CORE if k != slot]],
                "D": [first, b, c],
                "E": [first, b, second],
            }[arm]
            row = lineup(trio, trio[(i // 3) % 3])
            tasks.append((inherited, slot, row))
        for trial in range(COUNT):
            ids = [i for i, r in enumerate(result) if r is None]
            if not ids:
                break
            drafts = model.redraft_slots_batch(
                [(tasks[i][0], [tasks[i][1] - 1], arm == "C") for i in ids],
                index,
                meta,
                rng,
                device,
                forced_species_list=[anchors[i] if arm == "D" else None for i in ids],
                exec_temp=0.3,
                precomputed=tables,
            )
            for i, draft in zip(ids, drafts, strict=True):
                if draft is None:
                    continue
                inherited, slot, row = tasks[i]
                # Preserve literal parent strings in every untouched position.
                parts = inherited.split("]")
                parts[slot - 1] = draft.packed.split("]")[slot - 1]
                packed = "]".join(parts)
                sets = _sets(packed)
                key = tuple(sorted(sets))
                if key in seen or not _legal(index.helper, packed, sets):
                    continue
                if arm != "C" and base(sets[slot - 1][0]) in species:
                    continue
                changed = [j + 1 for j in range(6) if sets[j] != original[j]]
                assert len(changed) == (2 if arm == "E" else 1)
                assert all(str(k) in row for k in changed)
                if arm == "C":
                    assert [s[0] for s in original] == [s[0] for s in sets]
                else:
                    assert sets[RESERVE[i % 3] - 1][0] == anchors[i]
                seen.add(key)
                result[i] = {
                    "packed": packed,
                    "row": row,
                    "changed": changed,
                    "species": [sets[k - 1][0] for k in changed],
                    "new_sets": [k for k in changed if sets[k - 1] not in bank],
                    "new_movesets": [
                        k
                        for k in changed
                        if (sets[k - 1][0], sets[k - 1][3]) not in moves
                    ],
                    "anchor_slot": None if arm == "C" else RESERVE[i % 3],
                    "attempts": trial + 1,
                }
        if any(v is None for v in result):
            raise RuntimeError((arm, [i for i, v in enumerate(result) if v is None]))
        print(
            arm,
            "teams",
            len(result),
            "new sets",
            sum(len(d["new_sets"]) for d in result),
            "new movesets",
            sum(len(d["new_movesets"]) for d in result),
            flush=True,
        )
    _check_roster([r["packed"] for group in output.values() for r in group])
    pairs = {
        tuple(sorted((a[0], b[0])))
        for t in past["pool"] + past["history"]
        for a, b in combinations(_sets(t), 2)
    }
    novel = []
    partners = Counter()
    for i, (d, e) in enumerate(zip(output["D"], output["E"], strict=True)):
        j = e["anchor_slot"] - 1
        assert d["packed"].split("]")[j] == e["packed"].split("]")[j]
        other = 1 - e["changed"].index(e["anchor_slot"])
        partners[e["species"][other]] += 1
        if tuple(sorted(e["species"])) not in pairs:
            novel.append(i)
    print("historical pairs", len(pairs), "new E pair IDs (zero-based)", novel)
    print("E partner forms", len(partners), partners.most_common())
    return output


if __name__ == "__main__":
    OUT.write_text(json.dumps(generate(), indent=2), encoding="utf8")
