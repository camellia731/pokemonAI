#!/usr/bin/env node
/**
 * Export English `desc` / `shortDesc` text for moves, abilities, and items from
 * a built Pokemon Showdown checkout (`third_party/pokemon-showdown`).
 *
 * Usage:
 *   node pokezero/export_showdown_text.js <showdown_dir> [out_json_path] [--from-ts]
 */
'use strict';

const fs = require('fs');
const path = require('path');

const args = process.argv.slice(2);
const fromTsFlag = args.includes('--from-ts');
const posArgs = args.filter((a) => !a.startsWith('--'));
const showdownDir = posArgs[0];
const outPath = posArgs[1] || null;
if (!showdownDir) {
  console.error('usage: export_showdown_text.js <showdown_dir> [out_json_path] [--from-ts]');
  process.exit(2);
}

const SD = path.resolve(showdownDir);

function loadExport(relPathNoExt, exportKey) {
  const candidates = fromTsFlag
    ? [`${relPathNoExt}.ts`, `${relPathNoExt}.js`]
    : [`${relPathNoExt}.js`, `${relPathNoExt}.ts`];
  for (const rel of candidates) {
    const full = path.join(SD, rel);
    if (!fs.existsSync(full)) continue;
    const mod = require(full);
    return mod[exportKey] || mod.default || mod || {};
  }
  return {};
}

function pickTextFields(entry) {
  const rec = {};
  if (entry && typeof entry.desc === 'string' && entry.desc.trim()) {
    rec.desc = entry.desc.trim();
  }
  if (entry && typeof entry.shortDesc === 'string' && entry.shortDesc.trim()) {
    rec.shortDesc = entry.shortDesc.trim();
  }
  if (entry && entry.champions && typeof entry.champions === 'object') {
    if (typeof entry.champions.desc === 'string' && entry.champions.desc.trim()) {
      rec.desc = entry.champions.desc.trim();
    }
    if (typeof entry.champions.shortDesc === 'string' && entry.champions.shortDesc.trim()) {
      rec.shortDesc = entry.champions.shortDesc.trim();
    }
  }
  return rec;
}

function buildSection(fileStem, exportKey) {
  const basePrefix = fromTsFlag ? 'data' : path.join('dist', 'data');
  const base = loadExport(path.join(basePrefix, 'text', fileStem), exportKey);
  const modText = loadExport(
    path.join(basePrefix, 'mods', 'champions', 'text', fileStem),
    exportKey,
  );
  const out = {};
  for (const [id, entry] of Object.entries(base)) {
    const picked = pickTextFields(entry);
    if (Object.keys(picked).length > 0) {
      out[id] = picked;
    }
  }
  for (const [id, entry] of Object.entries(modText)) {
    if (!entry || typeof entry !== 'object') continue;
    const picked = pickTextFields(entry);
    if (entry.inherit && out[id]) {
      const merged = { ...out[id], ...picked };
      if (Object.keys(merged).length > 0) out[id] = merged;
    } else if (Object.keys(picked).length > 0) {
      out[id] = picked;
    }
  }
  return out;
}

const result = {
  moves: buildSection('moves', 'MovesText'),
  abilities: buildSection('abilities', 'AbilitiesText'),
  items: buildSection('items', 'ItemsText'),
};

const jsonStr = JSON.stringify(result);
if (outPath) {
  const absOut = path.resolve(outPath);
  fs.mkdirSync(path.dirname(absOut), { recursive: true });
  fs.writeFileSync(absOut, jsonStr, 'utf8');
  console.error(
    `Exported Showdown text to ${absOut}: moves=${Object.keys(result.moves).length}, abilities=${Object.keys(result.abilities).length}, items=${Object.keys(result.items).length}`,
  );
} else {
  process.stdout.write(jsonStr);
}
