import type { DeformerTree } from '../types/deformerTree';
import { PARAM_DEFINITIONS, type ParamId, type ParamValues } from '../types/live2d';

export interface KeyformEntry {
  flatIndex: number;
  coords: number[];
  values: number[];
  label: string;
  paramPatch: Partial<ParamValues>;
}

const PARAM_DEF_MAP = new Map(PARAM_DEFINITIONS.map((d) => [d.id, d]));

export function formatTickValue(v: number): string {
  const rounded = Math.round(v * 100) / 100;
  if (Object.is(rounded, -0) || rounded === 0) return '0';
  const str = Number.isInteger(rounded) ? String(rounded) : String(rounded);
  return rounded > 0 ? `+${str}` : str;
}

export function getParamShortLabel(paramId: ParamId): string {
  const def = PARAM_DEF_MAP.get(paramId);
  return def ? def.labelZh : paramId.replace(/^Param/, '');
}

export function isPhysicsOrAutoParam(paramId: ParamId): boolean {
  if (paramId === 'ParamBreath') return true;
  const def = PARAM_DEF_MAP.get(paramId);
  return Boolean(def?.readOnlyPhysics);
}

/**
 * Enumerates all N-dimensional keyform coordinates in exact row-major order.
 */
export function enumerateBindingKeyforms(
  paramIds: readonly ParamId[],
  keyValues: readonly (readonly number[])[]
): KeyformEntry[] {
  const n = Math.min(paramIds.length, keyValues.length);
  if (n === 0) {
    return [
      {
        flatIndex: 0,
        coords: [],
        values: [],
        label: '默认',
        paramPatch: {},
      },
    ];
  }

  const dims = keyValues.slice(0, n).map((ticks) => Math.max(1, ticks.length));
  const total = dims.reduce((acc, d) => acc * d, 1);
  const out: KeyformEntry[] = new Array(total);

  for (let flat = 0; flat < total; flat++) {
    const coords = new Array<number>(n);
    const values = new Array<number>(n);
    const paramPatch: Partial<ParamValues> = {};
    let rem = flat;
    for (let d = n - 1; d >= 0; d--) {
      const dim = dims[d];
      const idx = rem % dim;
      rem = Math.floor(rem / dim);
      coords[d] = idx;
      const val = keyValues[d][idx] ?? 0;
      values[d] = val;
      paramPatch[paramIds[d]] = val;
    }
    const label =
      n === 1
        ? formatTickValue(values[0])
        : `(${values.map(formatTickValue).join(', ')})`;
    out[flat] = {
      flatIndex: flat,
      coords,
      values,
      label,
      paramPatch,
    };
  }

  return out;
}

/**
 * Returns the exact matching row-major keyform index if every bound parameter is within `eps`
 * of a key tick; otherwise returns `null`.
 */
export function findMatchingKeyformIndex(
  paramIds: readonly ParamId[],
  keyValues: readonly (readonly number[])[],
  params: Partial<ParamValues>,
  eps = 1e-3
): number | null {
  const n = Math.min(paramIds.length, keyValues.length);
  if (n === 0) return 0;

  let flat = 0;
  for (let d = 0; d < n; d++) {
    const ticks = keyValues[d];
    const dim = ticks.length;
    if (dim === 0) return null;
    const raw = params[paramIds[d]];
    const val = typeof raw === 'number' && Number.isFinite(raw) ? raw : 0;
    const span = dim > 1 ? Math.abs(ticks[dim - 1] - ticks[0]) : 1;
    const tol = Math.max(eps, span * 1e-4);

    let matched = -1;
    for (let k = 0; k < dim; k++) {
      if (Math.abs(val - ticks[k]) <= tol) {
        matched = k;
        break;
      }
    }
    if (matched < 0) return null;
    flat = flat * dim + matched;
  }
  return flat;
}

/**
 * Returns the nearest KeyformEntry (exact match if already on a tick).
 */
export function findNearestKeyformEntry(
  paramIds: readonly ParamId[],
  keyValues: readonly (readonly number[])[],
  params: Partial<ParamValues>
): KeyformEntry {
  const entries = enumerateBindingKeyforms(paramIds, keyValues);
  const n = Math.min(paramIds.length, keyValues.length);
  if (n === 0 || entries.length <= 1) return entries[0];

  let flat = 0;
  for (let d = 0; d < n; d++) {
    const ticks = keyValues[d];
    const dim = ticks.length;
    const raw = params[paramIds[d]];
    const val = typeof raw === 'number' && Number.isFinite(raw) ? raw : 0;

    let bestIdx = 0;
    let bestDist = Infinity;
    for (let k = 0; k < dim; k++) {
      const dist = Math.abs(val - ticks[k]);
      if (dist < bestDist) {
        bestDist = dist;
        bestIdx = k;
      }
    }
    flat = flat * dim + bestIdx;
  }
  return entries[flat] ?? entries[0];
}

export function cloneDeformerTree(tree: DeformerTree): DeformerTree {
  if (typeof structuredClone === 'function') {
    return structuredClone(tree);
  }
  return JSON.parse(JSON.stringify(tree)) as DeformerTree;
}
