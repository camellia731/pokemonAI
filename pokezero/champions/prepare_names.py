"""Build a Japanese name dictionary from a pinned PokéAPI CSV data revision."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from io import StringIO
import json
from pathlib import Path
from urllib.request import urlopen

from pokezero.teams import to_id


REVISION = "de6760be38b60a3024f1d9054330ff265f0dc619"
ROOT = f"https://raw.githubusercontent.com/PokeAPI/pokeapi/{REVISION}/data/v2/csv/"
DATASETS = {
    "species": ("species", "pokemon_species", "pokemon_species_names", "pokemon_species_id"),
    "form": ("species", "pokemon_forms", "pokemon_form_names", "pokemon_form_id"),
    "move": ("moves", "moves", "move_names", "move_id"),
    "item": ("items", "items", "item_names", "item_id"),
    "ability": ("abilities", "abilities", "ability_names", "ability_id"),
}


def table(name):
    with urlopen(ROOT + name + ".csv", timeout=20) as response:
        return list(csv.DictReader(StringIO(response.read().decode("utf-8"))))


def make_dataset(spec, legal):
    _, entities, names, foreign_key = spec
    entity_rows = table(entities)
    candidates = {}
    for name in table(names):
        lang = name["local_language_id"]
        if lang in ("1", "9", "11"):
            candidates.setdefault(name[foreign_key], {})[lang] = name["name"] if "name" in name else name["pokemon_name"]
    result = {}
    for row in entity_rows:
        aliases = candidates.get(row["id"], {})
        jp = list(dict.fromkeys(aliases[k] for k in ("11", "1") if aliases.get(k)))
        if not jp:
            continue
        native = row["identifier"]
        gender_short = native.replace("-female", "-f").replace("-male", "-m")
        region_short = native.replace("-alolan", "-alola").replace("-hisuian", "-hisui").replace("-galarian", "-galar")
        for possible in (native, aliases.get("9", ""), gender_short, region_short):
            identifier = to_id(possible)
            if identifier in legal:
                result.setdefault(identifier, jp)
                break
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("format_json", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    data = json.loads(options.format_json.read_text(encoding="utf-8"))
    with ThreadPoolExecutor(max_workers=len(DATASETS)) as pool:
        names = {kind: pool.submit(make_dataset, spec, {row["id"] for row in data[spec[0]]})
                 for kind, spec in DATASETS.items()}
    output = {kind: names[kind].result() for kind in DATASETS if kind != "form"}
    for identifier, aliases in names["form"].result().items():
        output["species"].setdefault(identifier, aliases)
    species_by_name = {entry["name"]: entry["id"] for entry in data["species"]}
    for entry in data["species"]:
        base = species_by_name.get(entry.get("baseSpecies"))
        aliases = output["species"].get(base)
        if entry.get("isMega") and aliases:
            forme = entry.get("forme", "")
            suffix = forme.split("-")[-1] if forme in ("Mega-X", "Mega-Y", "Mega-Z") else ""
            output["species"].setdefault(entry["id"], [f"メガ{alias}{suffix}" for alias in aliases])
    options.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(", ".join(f"{kind}: {len(entries)}/{len(data[DATASETS[kind][0]])}" for kind, entries in output.items()))


if __name__ == "__main__":
    main()
