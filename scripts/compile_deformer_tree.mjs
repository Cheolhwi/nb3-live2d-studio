#!/usr/bin/env node
/**
 * Compiles & bakes a complete Live2D Cubism-style `deformerTree` into one or more `rig.json` files.
 *
 * Usage:
 *   node scripts/compile_deformer_tree.mjs                         # bakes all default models
 *   node scripts/compile_deformer_tree.mjs public/model/rig.json   # bakes specific rig.json path(s)
 */

import fs from 'fs';
import path from 'path';
import { pathToFileURL } from 'url';
import { compileAutoRig } from '../src/engine/autoRigCompiler.ts';

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');

export const DEFAULT_RIG_PATHS = [
  path.join(ROOT, 'public', 'model', 'rig.json'),
  path.join(ROOT, 'public', 'models', 'katana_girl', 'rig.json'),
  path.join(ROOT, 'public', 'models', 'char_1796875719034_f1ab90', 'rig.json'),
];

/**
 * Validates structural integrity & numeric finiteness of a compiled DeformerTree.
 * Throws if any NaN/Infinity, missing parent, cycle, length mismatch, or missing ArtMesh is found.
 */
export function validateDeformerTree(tree, manifest) {
  let nanCount = 0;
  const checkNumeric = (val, ctx) => {
    if (typeof val === 'number') {
      if (!Number.isFinite(val)) {
        nanCount++;
        throw new Error(`Non-finite number (${val}) at ${ctx}`);
      }
      return;
    }
    if (Array.isArray(val)) {
      for (let i = 0; i < val.length; i++) checkNumeric(val[i], `${ctx}[${i}]`);
      return;
    }
    if (val && typeof val === 'object') {
      for (const [k, v] of Object.entries(val)) checkNumeric(v, `${ctx}.${k}`);
    }
  };
  checkNumeric(tree, 'deformerTree');

  const nodeMap = new Map();
  let warpCount = 0;
  let rotCount = 0;
  let deformerBindingCount = 0;
  let deformerKeyformCount = 0;

  for (const d of tree.deformers) {
    if (nodeMap.has(d.id)) {
      throw new Error(`Duplicate deformer ID: ${d.id}`);
    }
    nodeMap.set(d.id, d);
    if (d.type === 'warp') warpCount++;
    else rotCount++;
  }

  // Check parent links and cycle freedom
  for (const d of tree.deformers) {
    const seen = new Set([d.id]);
    let cur = d.parentId;
    while (cur !== null) {
      if (!nodeMap.has(cur)) {
        throw new Error(`Deformer ${d.id} references missing parentId: ${cur}`);
      }
      if (seen.has(cur)) {
        throw new Error(`Cycle detected in deformer tree at ${d.id} -> ${cur}`);
      }
      seen.add(cur);
      cur = nodeMap.get(cur).parentId;
    }

    const expectedCpCount = d.type === 'warp' ? (d.cols + 1) * (d.rows + 1) : 0;
    for (const b of d.bindings) {
      deformerBindingCount++;
      const expectedLen =
        b.keyValues.length === 0 ? 1 : b.keyValues.reduce((acc, ticks) => acc * ticks.length, 1);
      if (b.keyforms.length !== expectedLen) {
        throw new Error(
          `Deformer ${d.id} binding ${b.id}: keyforms.length=${b.keyforms.length}, expected=${expectedLen}`
        );
      }
      deformerKeyformCount += b.keyforms.length;
      if (d.type === 'warp') {
        for (let k = 0; k < b.keyforms.length; k++) {
          const kf = b.keyforms[k];
          if (kf.dx.length !== expectedCpCount || kf.dy.length !== expectedCpCount) {
            throw new Error(
              `Warp ${d.id}.${b.id}[${k}]: cp length (${kf.dx.length}, ${kf.dy.length}) != ${expectedCpCount}`
            );
          }
        }
      }
    }
  }

  // Check ArtMesh coverage and bindings
  const meshMap = new Map();
  let meshBindingCount = 0;
  let meshKeyformCount = 0;
  for (const m of tree.artMeshes) {
    if (meshMap.has(m.partId)) {
      throw new Error(`Duplicate ArtMeshNode for partId: ${m.partId}`);
    }
    meshMap.set(m.partId, m);
    if (m.parentDeformerId !== null && !nodeMap.has(m.parentDeformerId)) {
      throw new Error(`ArtMesh ${m.partId} references missing parentDeformerId: ${m.parentDeformerId}`);
    }
    for (const b of m.bindings) {
      meshBindingCount++;
      const expectedLen =
        b.keyValues.length === 0 ? 1 : b.keyValues.reduce((acc, ticks) => acc * ticks.length, 1);
      if (b.keyforms.length !== expectedLen) {
        throw new Error(
          `ArtMesh ${m.partId} binding ${b.id}: keyforms.length=${b.keyforms.length}, expected=${expectedLen}`
        );
      }
      meshKeyformCount += b.keyforms.length;
      if (b.gridCols !== undefined && b.gridRows !== undefined) {
        const expectedCp = (b.gridCols + 1) * (b.gridRows + 1);
        for (let k = 0; k < b.keyforms.length; k++) {
          const kf = b.keyforms[k];
          if (kf.dx && kf.dx.length !== expectedCp) {
            throw new Error(`ArtMesh ${m.partId}.${b.id}[${k}].dx length ${kf.dx.length} != ${expectedCp}`);
          }
          if (kf.dy && kf.dy.length !== expectedCp) {
            throw new Error(`ArtMesh ${m.partId}.${b.id}[${k}].dy length ${kf.dy.length} != ${expectedCp}`);
          }
        }
      }
    }
  }

  for (const part of manifest.parts) {
    if (!meshMap.has(part.id)) {
      throw new Error(`Missing ArtMeshNode for manifest part: ${part.id}`);
    }
  }

  return {
    nanCount,
    totalDeformers: tree.deformers.length,
    rotationDeformers: rotCount,
    warpDeformers: warpCount,
    artMeshes: tree.artMeshes.length,
    deformerBindings: deformerBindingCount,
    deformerKeyforms: deformerKeyformCount,
    meshBindings: meshBindingCount,
    meshKeyforms: meshKeyformCount,
    totalKeyforms: deformerKeyformCount + meshKeyformCount,
  };
}

/**
 * Serializes `rig.json` cleanly while keeping `deformerTree` compact so baked rig files stay lean (< 250 KB).
 */
function serializeRigManifest(manifest) {
  const { deformerTree, ...rest } = manifest;
  if (!deformerTree) {
    return `${JSON.stringify(manifest, null, 2)}\n`;
  }
  const restJson = JSON.stringify(rest, null, 2);
  const treeCompact = JSON.stringify(deformerTree);
  return `${restJson.slice(0, -1)},\n  "deformerTree": ${treeCompact}\n}\n`;
}

/**
 * Compiles `deformerTree`, validates it, and writes it back into `rigJsonPath`.
 */
export function bakeDeformerTreeToRigJson(rigJsonPath) {
  const absPath = path.resolve(rigJsonPath);
  const raw = fs.readFileSync(absPath, 'utf-8');
  const manifest = JSON.parse(raw);

  const tree = compileAutoRig(manifest);
  const stats = validateDeformerTree(tree, manifest);

  manifest.deformerTree = tree;
  const serialized = serializeRigManifest(manifest);
  fs.writeFileSync(absPath, serialized, 'utf-8');

  const sizeBytes = Buffer.byteLength(serialized, 'utf-8');
  return {
    path: absPath,
    modelName: manifest.modelName,
    sizeBytes,
    sizeKb: Math.round((sizeBytes / 1024) * 100) / 100,
    stats,
  };
}

// CLI execution
if (
  process.argv[1] &&
  pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url
) {
  const args = process.argv.slice(2).filter((a) => a !== '--all');
  const targets = args.length > 0 ? args : DEFAULT_RIG_PATHS;

  const results = [];
  for (const target of targets) {
    const res = bakeDeformerTreeToRigJson(target);
    results.push(res);
    console.log(
      `[OK] ${path.relative(ROOT, res.path)} | deformers=${res.stats.totalDeformers} (rot=${res.stats.rotationDeformers}, warp=${res.stats.warpDeformers}) | artMeshes=${res.stats.artMeshes} | keyforms=${res.stats.totalKeyforms} | size=${res.sizeKb} KB`
    );
  }
}
