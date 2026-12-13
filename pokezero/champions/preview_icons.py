"""Match Champions portraits against transparent sprite thumbnails."""

from __future__ import annotations

from pathlib import Path
import re

import cv2
import numpy as np


GRID = 32
SCALES = (1.0,)
RETRY_SCALES = (.96, 1.04)
OFFSETS = (-2, 0, 2)
ALIASES = {
    "basculegionfemale": "basculegionf",
    "gourgeistjumbo": "gourgeistsuper",
    "indeedeefemale": "indeedeef",
    "meowsticfemale": "meowsticf",
    "maushold": "mausholdfour",
    "mausholdthree": "maushold",
}


def icon_id(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


class PreviewIcons:
    def __init__(self, directory: Path, species, *, include_battle=False, shiny_directory=None):
        species_indices = {}
        template_indices = []
        templates = []
        self.shiny_names = set()
        for source, shiny in ((directory, False), (shiny_directory, True)):
            if source is None:
                continue
            for path in sorted(source.glob("*.png")):
                identifier = icon_id(path.stem)
                if not shiny:
                    identifier = ALIASES.get(identifier, identifier)
                entry = species.get(identifier)
                if not entry or (entry.get("battleOnly") and not include_battle):
                    continue
                image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                if image is None or image.ndim != 3 or image.shape[2] != 4:
                    continue
                tile = cv2.resize(image, (GRID, GRID), interpolation=cv2.INTER_AREA).astype(np.float32)
                if np.count_nonzero(tile[:, :, 3] > 145) < 24:
                    continue
                index = species_indices.setdefault(identifier, len(species_indices))
                template_indices.append(index)
                templates.append(tile)
                if shiny:
                    self.shiny_names.add(identifier)
        self.names = list(species_indices)
        self.template_indices = np.asarray(template_indices, dtype=np.intp)
        self.weights = self.colours = self.constant = None
        if templates:
            bank = np.stack(templates)
            colour = bank[:, :, :, :3]
            weight = np.clip((bank[:, :, :, 3] - 145) / 110, 0, 1)
            weight /= 3 * weight.sum(axis=(1, 2), keepdims=True)
            self.weights = weight.reshape(len(bank), -1)
            self.colours = (weight[:, :, :, None] * colour).reshape(len(bank), -1)
            self.constant = (weight[:, :, :, None] * np.square(colour)).sum(axis=(1, 2, 3))

    def scores(self, image, boxes, scales):
        height, width = image.shape[:2]
        tiles = []
        for x, y, w, h in boxes:
            center_x = (x + w / 2) * width
            center_y = (y + h / 2) * height
            for scale in scales:
                side = h * height * (52 / 49) * scale
                step = side / GRID
                for dx in OFFSETS:
                    for dy in OFFSETS:
                        left = center_x - side / 2 + dx * side / 52 + step / 2
                        top = center_y - side / 2 + dy * side / 52 + step / 2
                        transform = np.float32([[step, 0, left], [0, step, top]])
                        tiles.append(cv2.warpAffine(image, transform, (GRID, GRID),
                                                   flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP))
        queries = np.stack(tiles).astype(np.float32)
        cross = cv2.gemm(queries.reshape(len(queries), -1), self.colours, -2, None, 0, flags=cv2.GEMM_2_T)
        energy = np.square(queries).sum(axis=3).reshape(len(queries), -1)
        errors = cross + cv2.gemm(energy, self.weights, 1, None, 0, flags=cv2.GEMM_2_T) + self.constant
        variants = np.maximum(errors, 0).reshape(len(boxes), -1, len(self.template_indices)).min(axis=1)
        by_species = np.full((len(self.names), len(boxes)), np.inf, dtype=np.float32)
        np.minimum.at(by_species, self.template_indices, variants.T)
        return np.sqrt(by_species.T)

    def decide(self, row):
        best, second = np.argsort(row)[:2]
        error = float(row[best])
        margin = float(row[second] - error)
        if error <= 44 and margin >= 8:
            return self.names[best], round(1 - error / 255, 3)
        return None, 0.0

    def match(self, image, boxes):
        if len(self.names) < 2 or not boxes:
            return {}
        keys = list(boxes)
        scores = self.scores(image, [boxes[key] for key in keys], SCALES)
        matches = {key: self.decide(row) for key, row in zip(keys, scores)}
        unresolved = [index for index, key in enumerate(keys) if not matches[key][0]]
        if unresolved:
            retries = self.scores(image, [boxes[keys[index]] for index in unresolved], RETRY_SCALES)
            for index, row in zip(unresolved, retries):
                matches[keys[index]] = self.decide(np.minimum(scores[index], row))
        return matches
