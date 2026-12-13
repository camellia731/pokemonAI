"""Cache the PokéAPI Champions menu icons under the format's species IDs."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha1
import json
from pathlib import Path
from urllib.request import urlopen

from .engine import FORMAT
from .preview_icons import ALIASES, icon_id


SPRITES_REV = "c0542f7c51215d9672439012838c99f520596cbd"
DATA_REV = "de6760be38b60a3024f1d9054330ff265f0dc619"
ICON_PATH = "sprites/pokemon/versions/generation-ix/champions/icons/shiny"
RAW = "https://raw.githubusercontent.com/PokeAPI"
FORM_NAMES = {
    "maushold": "maushold-family-of-three",
    "mausholdfour": "maushold-family-of-four",
    **{f"squawkabilly{colour}": f"squawkabilly-{colour}-plumage"
       for colour in ("blue", "white", "yellow")},
    **{f"taurospaldea{breed}": f"tauros-paldea-{breed}-breed"
       for breed in ("aqua", "blaze", "combat")},
}
ALCREMIE = ("caramel-swirl", "lemon-cream", "matcha-cream", "mint-cream",
            "rainbow-swirl", "ruby-cream", "ruby-swirl")


def download(url):
    with urlopen(url, timeout=30) as response:
        return response.read()


def csv_rows(name):
    data = download(f"{RAW}/pokeapi/{DATA_REV}/data/v2/csv/{name}.csv")
    return csv.DictReader(data.decode("utf-8").splitlines())


def index_icons(files):
    names = defaultdict(set)
    base_names = {row["id"]: row["identifier"] for row in csv_rows("pokemon_species")}
    for mon in csv_rows("pokemon"):
        number = mon["id"]
        if number in files:
            names[icon_id(mon["identifier"])].add(number)
            if mon["is_default"] == "1":
                names[icon_id(base_names[mon["species_id"]])].add(number)
    for form in csv_rows("pokemon_forms"):
        number = form["pokemon_id"]
        file = f'{number}-{form["form_identifier"]}'
        if file in files:
            names[icon_id(form["identifier"])].add(file)
        if form["is_default"] == "1" and number in files:
            names[icon_id(form["identifier"])].add(number)
    for style in ALCREMIE:
        file = f"869-{style}-strawberry-sweet"
        if file in files:
            names[icon_id("alcremie-" + style)].add(file)
    return names


def git_blob_sha(data):
    return sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def prepare(directory):
    data = json.loads((directory / f"{FORMAT}.json").read_text(encoding="utf-8"))
    species = {row["id"] for row in data["species"]}
    source = directory / "champions-sprites" / "sprites"
    if not source.is_dir():
        raise ValueError("通常色アイコンの sprites フォルダーを配置してください")
    index_url = f"https://api.github.com/repos/PokeAPI/sprites/contents/{ICON_PATH}?ref={SPRITES_REV}"
    index = json.loads(download(index_url))
    files = {row["name"].removesuffix(".png"): row for row in index if row["name"].endswith(".png")}
    names = index_icons(files)
    mapping, unresolved = {}, []
    for path in sorted(source.glob("*.png")):
        raw_id = icon_id(path.stem)
        identifier = ALIASES.get(raw_id, raw_id)
        if identifier not in species:
            continue
        if identifier in FORM_NAMES:
            candidates = names[icon_id(FORM_NAMES[identifier])]
        else:
            candidates = names[identifier] | names[raw_id]
        if len(candidates) == 1:
            mapping[identifier] = files[next(iter(candidates))]
        else:
            unresolved.append(identifier)

    target = directory / "shiny-icons"
    target.mkdir(parents=True, exist_ok=True)

    def fetch(item):
        identifier, entry = item
        path = target / f"{identifier}.png"
        if path.is_file() and git_blob_sha(path.read_bytes()) == entry["sha"]:
            return
        image = download(f"{RAW}/sprites/{SPRITES_REV}/{ICON_PATH}/{entry['name']}")
        if not image.startswith(b"\x89PNG\r\n\x1a\n") or git_blob_sha(image) != entry["sha"]:
            raise ValueError(f"色違いアイコンを検証できません: {identifier}")
        temp = path.with_suffix(".tmp")
        temp.write_bytes(image)
        temp.replace(path)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch, mapping.items()))
    return len(mapping), unresolved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path(__file__).with_name("local"))
    count, unresolved = prepare(parser.parse_args().directory)
    print(f"Loaded {count} shiny icons.")
    if unresolved:
        print("No unambiguous icon for: " + ", ".join(unresolved))
