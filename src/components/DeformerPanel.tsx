import { useEffect, useMemo, useState } from 'react';
import type {
  DeformerNode,
  DeformerTree,
  RotationKeyform,
} from '../types/deformerTree';
import type { Live2DPartMeta, ParamValues } from '../types/live2d';
import {
  enumerateBindingKeyforms,
  findMatchingKeyformIndex,
  getParamShortLabel,
} from '../utils/keyformHelpers';
import { SwissSlider } from './SwissSlider';

interface DeformerPanelProps {
  tree: DeformerTree | null;
  parts: Live2DPartMeta[];
  params: ParamValues;
  selectedDeformerId: string | null;
  selectedBindingIndex: number;
  selectedKeyformIndex: number;
  showOverlay: boolean;
  treeVersion: number;
  onSelectDeformer: (id: string) => void;
  onSelectBinding: (index: number) => void;
  onSelectKeyform: (bindingIndex: number, keyformIndex: number, paramPatch: Partial<ParamValues>) => void;
  onToggleOverlay: () => void;
  onUpdateRotationKeyform: (
    deformerId: string,
    bindingIndex: number,
    keyformIndex: number,
    patch: Partial<RotationKeyform>
  ) => void;
  onScaleWarpKeyform: (
    deformerId: string,
    bindingIndex: number,
    keyformIndex: number,
    factor: number
  ) => void;
  onResetCurrentKeyform: (
    deformerId: string,
    bindingIndex: number,
    keyformIndex: number
  ) => void;
  onResetAllDeformers: () => void;
  onExportRigJson: () => void;
}

interface TreeRow {
  node: DeformerNode;
  depth: number;
  hasChildren: boolean;
  directMeshCount: number;
}

export function DeformerPanel({
  tree,
  parts,
  params,
  selectedDeformerId,
  selectedBindingIndex,
  selectedKeyformIndex,
  showOverlay,
  treeVersion,
  onSelectDeformer,
  onSelectBinding,
  onSelectKeyform,
  onToggleOverlay,
  onUpdateRotationKeyform,
  onScaleWarpKeyform,
  onResetCurrentKeyform,
  onResetAllDeformers,
  onExportRigJson,
}: DeformerPanelProps) {
  const [collapsedIds, setCollapsedIds] = useState<Record<string, boolean>>({});
  const [searchQuery, setSearchQuery] = useState('');

  const partMetaMap = useMemo(() => {
    const map = new Map<string, Live2DPartMeta>();
    for (const p of parts) map.set(p.id, p);
    return map;
  }, [parts]);

  // Build parent -> children adjacency and direct bound ArtMesh lookup
  const { childrenMap, directMeshMap, nodeMap, roots } = useMemo(() => {
    const cMap = new Map<string, DeformerNode[]>();
    const mMap = new Map<string, string[]>();
    const nMap = new Map<string, DeformerNode>();
    const rootNodes: DeformerNode[] = [];

    if (!tree) {
      return { childrenMap: cMap, directMeshMap: mMap, nodeMap: nMap, roots: rootNodes };
    }

    for (const d of tree.deformers) {
      nMap.set(d.id, d);
    }
    for (const d of tree.deformers) {
      if (d.parentId && nMap.has(d.parentId)) {
        const arr = cMap.get(d.parentId);
        if (arr) arr.push(d);
        else cMap.set(d.parentId, [d]);
      } else {
        rootNodes.push(d);
      }
    }
    for (const am of tree.artMeshes) {
      if (am.parentDeformerId) {
        const arr = mMap.get(am.parentDeformerId);
        if (arr) arr.push(am.partId);
        else mMap.set(am.parentDeformerId, [am.partId]);
      }
    }

    return { childrenMap: cMap, directMeshMap: mMap, nodeMap: nMap, roots: rootNodes };
  }, [tree]);

  // Flatten visible hierarchy rows respecting collapse state & search filter
  const visibleRows = useMemo<TreeRow[]>(() => {
    if (!tree) return [];
    const q = searchQuery.trim().toLowerCase();
    if (q) {
      return tree.deformers
        .filter((d) => {
          const zh = (d.nameZh ?? '').toLowerCase();
          return d.id.toLowerCase().includes(q) || d.name.toLowerCase().includes(q) || zh.includes(q);
        })
        .map((d) => ({
          node: d,
          depth: 0,
          hasChildren: (childrenMap.get(d.id)?.length ?? 0) > 0,
          directMeshCount: directMeshMap.get(d.id)?.length ?? 0,
        }));
    }

    const rows: TreeRow[] = [];
    const visited = new Set<string>();
    const walk = (node: DeformerNode, depth: number) => {
      if (visited.has(node.id)) return;
      visited.add(node.id);
      const kids = childrenMap.get(node.id) ?? [];
      rows.push({
        node,
        depth,
        hasChildren: kids.length > 0,
        directMeshCount: directMeshMap.get(node.id)?.length ?? 0,
      });
      if (!collapsedIds[node.id]) {
        for (const child of kids) {
          walk(child, depth + 1);
        }
      }
    };
    for (const r of roots) walk(r, 0);
    return rows;
  }, [tree, searchQuery, childrenMap, directMeshMap, roots, collapsedIds]);

  const selectedNode = useMemo(
    () => (selectedDeformerId ? nodeMap.get(selectedDeformerId) ?? null : null),
    [selectedDeformerId, nodeMap, treeVersion]
  );

  // Clamp selected binding index when node changes
  const safeBindingIndex = useMemo(() => {
    if (!selectedNode || selectedNode.bindings.length === 0) return 0;
    return Math.max(0, Math.min(selectedNode.bindings.length - 1, selectedBindingIndex));
  }, [selectedNode, selectedBindingIndex]);

  const activeBinding = selectedNode?.bindings[safeBindingIndex] ?? null;

  const keyformEntries = useMemo(() => {
    if (!activeBinding) return [];
    return enumerateBindingKeyforms(activeBinding.paramIds, activeBinding.keyValues);
  }, [activeBinding]);

  const exactMatchedKfIdx = useMemo(() => {
    if (!activeBinding) return null;
    return findMatchingKeyformIndex(activeBinding.paramIds, activeBinding.keyValues, params);
  }, [activeBinding, params]);

  const safeKeyformIndex = useMemo(() => {
    if (keyformEntries.length === 0) return 0;
    if (exactMatchedKfIdx !== null && exactMatchedKfIdx < keyformEntries.length) {
      return exactMatchedKfIdx;
    }
    return Math.max(0, Math.min(keyformEntries.length - 1, selectedKeyformIndex));
  }, [keyformEntries.length, exactMatchedKfIdx, selectedKeyformIndex]);

  // Expand ancestor path whenever selectedDeformerId changes programmatically
  useEffect(() => {
    if (!selectedDeformerId) return;
    const toExpand: string[] = [];
    let cur = nodeMap.get(selectedDeformerId)?.parentId ?? null;
    const seen = new Set<string>();
    while (cur && !seen.has(cur)) {
      seen.add(cur);
      toExpand.push(cur);
      cur = nodeMap.get(cur)?.parentId ?? null;
    }
    if (toExpand.length > 0) {
      setCollapsedIds((prev) => {
        let changed = false;
        const next = { ...prev };
        for (const id of toExpand) {
          if (next[id]) {
            next[id] = false;
            changed = true;
          }
        }
        return changed ? next : prev;
      });
    }
  }, [selectedDeformerId, nodeMap]);

  if (!tree) {
    return (
      <div className="flex-1 flex items-center justify-center p-5 text-[12px] text-[var(--grey)]">
        等待模型变形器树加载...
      </div>
    );
  }

  const boundMeshes = selectedNode ? directMeshMap.get(selectedNode.id) ?? [] : [];
  const activeRotKf: RotationKeyform | null =
    selectedNode && selectedNode.type === 'rotation' && activeBinding
      ? (selectedNode.bindings[safeBindingIndex]?.keyforms[safeKeyformIndex] ?? null)
      : null;

  const is2DBinding = activeBinding ? activeBinding.paramIds.length === 2 : false;
  const gridCols2D = is2DBinding && activeBinding ? Math.max(1, activeBinding.keyValues[1]?.length ?? 3) : 3;

  const ensureSnappedAndUpdateRotation = (patch: Partial<RotationKeyform>) => {
    if (!selectedNode || !activeBinding) return;
    if (exactMatchedKfIdx !== safeKeyformIndex) {
      const entry = keyformEntries[safeKeyformIndex];
      if (entry) {
        onSelectKeyform(safeBindingIndex, safeKeyformIndex, entry.paramPatch);
      }
    }
    onUpdateRotationKeyform(selectedNode.id, safeBindingIndex, safeKeyformIndex, patch);
  };

  return (
    <div className="flex-1 flex flex-col min-h-0">
      {/* Top Bar: Overlay Toggle + Quick Filter */}
      <div className="px-3.5 py-2.5 border-b border-[var(--line)] space-y-2 shrink-0">
        <div className="flex items-center justify-between text-[12px]">
          <span className="text-[var(--ink)] font-medium">显示变形器网格</span>
          <button
            onClick={onToggleOverlay}
            className={`px-2.5 h-6 border text-[11px] cursor-pointer transition-colors ${
              showOverlay
                ? 'border-[var(--ink)] bg-[var(--ink)] text-white'
                : 'border-[var(--line)] bg-paper text-[var(--grey)] hover:border-[var(--ink)] hover:text-[var(--ink)]'
            }`}
          >
            {showOverlay ? '已开启' : '已关闭'}
          </button>
        </div>
        <div className="flex items-center gap-1.5">
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="搜索变形器 ID 或名称..."
            className="flex-1 min-w-0 h-7 px-2 bg-[var(--soft)] border border-[var(--line)] focus:border-[var(--ink)] focus:bg-paper focus:outline-none text-[11px]"
          />
          <span className="num text-[10px] text-[var(--muted)] shrink-0">
            {tree.deformers.length} 节点
          </span>
        </div>
      </div>

      {/* Upper Half: Collapsible Deformer Tree Browser */}
      <div className="h-[38%] min-h-[140px] max-h-[260px] overflow-y-auto border-b border-[var(--line)] divide-y divide-[var(--line)]/60 shrink-0">
        {visibleRows.map(({ node, depth, hasChildren, directMeshCount }) => {
          const isSelected = node.id === selectedDeformerId;
          const isCollapsed = Boolean(collapsedIds[node.id]);
          const icon = node.type === 'rotation' ? '↻' : '⊞';
          return (
            <div
              key={node.id}
              onClick={() => onSelectDeformer(node.id)}
              style={{ paddingLeft: `${8 + depth * 12}px` }}
              className={`pr-2.5 py-1.5 flex items-center justify-between gap-1.5 cursor-pointer transition-colors ${
                isSelected
                  ? 'bg-[var(--ink)] text-white'
                  : 'bg-paper text-[var(--ink)] hover:bg-[var(--soft)]'
              }`}
            >
              <div className="flex items-center gap-1.5 min-w-0">
                {hasChildren && !searchQuery.trim() ? (
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      setCollapsedIds((prev) => ({ ...prev, [node.id]: !prev[node.id] }));
                    }}
                    className={`w-4 h-4 shrink-0 flex items-center justify-center text-[10px] cursor-pointer ${
                      isSelected ? 'text-white/80 hover:text-white' : 'text-[var(--grey)] hover:text-[var(--ink)]'
                    }`}
                    title={isCollapsed ? '展开子节点' : '收起子节点'}
                  >
                    {isCollapsed ? '▸' : '▾'}
                  </button>
                ) : (
                  <span className="w-4 h-4 shrink-0 inline-block" />
                )}
                <span
                  className={`text-[12px] shrink-0 leading-none ${
                    isSelected ? 'text-white' : 'text-[var(--ink)]'
                  }`}
                  title={node.type === 'rotation' ? '旋转变形器' : '曲面变形器'}
                >
                  {icon}
                </span>
                <span className="text-[11px] truncate font-medium">
                  {node.nameZh || node.name}
                </span>
              </div>

              <div className="flex items-center gap-1 shrink-0">
                {directMeshCount > 0 && (
                  <span
                    className={`num px-1.5 py-[1px] text-[10px] border ${
                      isSelected
                        ? 'border-white/40 text-white'
                        : 'border-[var(--line)] bg-[var(--soft)] text-[var(--grey)]'
                    }`}
                    title={`直接绑定 ${directMeshCount} 个 ArtMesh`}
                  >
                    {directMeshCount}
                  </span>
                )}
              </div>
            </div>
          );
        })}
        {visibleRows.length === 0 && (
          <div className="p-4 text-[11px] text-[var(--muted)] text-center">无匹配变形器</div>
        )}
      </div>

      {/* Lower Half: Selected Deformer Inspector & Keyform Editor */}
      <div className="flex-1 overflow-y-auto p-3.5 space-y-3.5 min-h-0">
        {selectedNode ? (
          <>
            {/* Node Metadata Header */}
            <div className="border border-[var(--line)] bg-[var(--soft)]/50 p-2.5 space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <div className="text-[12px] font-bold text-[var(--ink)] truncate">
                  {selectedNode.type === 'rotation' ? '↻' : '⊞'} {selectedNode.nameZh || selectedNode.name}
                </div>
                <span className="px-1.5 py-0.5 border border-[var(--ink)] text-[10px] text-[var(--ink)] shrink-0">
                  {selectedNode.type === 'rotation' ? '旋转变形器' : '曲面变形器'}
                </span>
              </div>
              <div className="text-[10px] text-[var(--grey)] num space-y-0.5">
                <div className="flex items-center justify-between gap-2">
                  <span>ID</span>
                  <span className="text-[var(--ink)] font-medium truncate">{selectedNode.id}</span>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span>父节点</span>
                  {selectedNode.parentId ? (
                    <button
                      type="button"
                      onClick={() => onSelectDeformer(selectedNode.parentId!)}
                      className="text-[var(--ink)] underline cursor-pointer truncate"
                    >
                      {selectedNode.parentId}
                    </button>
                  ) : (
                    <span className="text-[var(--muted)]">无（根节点）</span>
                  )}
                </div>
                {selectedNode.type === 'warp' && (
                  <div className="flex items-center justify-between gap-2">
                    <span>网格结构</span>
                    <span className="text-[var(--ink)]">
                      {selectedNode.cols}×{selectedNode.rows} ({(selectedNode.cols + 1) * (selectedNode.rows + 1)} 点 ·{' '}
                      {selectedNode.interp === 'cubicBezier' ? 'Bezier' : 'Bilinear'})
                    </span>
                  </div>
                )}
              </div>

              {/* Bound ArtMesh List */}
              <div className="pt-1.5 border-t border-[var(--line)]">
                <div className="text-[10px] text-[var(--grey)] mb-1">
                  绑定部件 ({boundMeshes.length})
                </div>
                {boundMeshes.length > 0 ? (
                  <div className="flex flex-wrap gap-1">
                    {boundMeshes.map((pid) => {
                      const pm = partMetaMap.get(pid);
                      return (
                        <span
                          key={pid}
                          className="px-1.5 py-0.5 bg-paper border border-[var(--line)] text-[10px] text-[var(--ink)]"
                          title={pid}
                        >
                          {pm ? pm.nameZh : pid}
                        </span>
                      );
                    })}
                  </div>
                ) : (
                  <div className="text-[10px] text-[var(--muted)]">仅驱动子变形器（无直接挂载网格）</div>
                )}
              </div>
            </div>

            {/* Parameter Binding Selector */}
            {selectedNode.bindings.length > 0 && (
              <div className="space-y-1.5">
                <div className="flex items-baseline justify-between text-[11px]">
                  <span className="text-[var(--grey)]">参数绑定 ({selectedNode.bindings.length})</span>
                  {activeBinding && (
                    <span className="num text-[10px] text-[var(--muted)] truncate max-w-[155px]">
                      {activeBinding.paramIds.join(' × ') || '常量'}
                    </span>
                  )}
                </div>
                <div className="flex flex-wrap gap-1">
                  {selectedNode.bindings.map((b, idx) => {
                    const active = idx === safeBindingIndex;
                    const label =
                      b.paramIds.length > 0
                        ? b.paramIds.map(getParamShortLabel).join(' × ')
                        : b.id;
                    return (
                      <button
                        key={b.id}
                        type="button"
                        onClick={() => onSelectBinding(idx)}
                        className={`px-2 py-1 border text-[11px] cursor-pointer transition-colors ${
                          active
                            ? 'border-[var(--ink)] bg-[var(--ink)] text-white font-medium'
                            : 'border-[var(--line)] bg-paper text-[var(--grey)] hover:border-[var(--ink)] hover:text-[var(--ink)]'
                        }`}
                      >
                        {label}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            {/* Keyform Tick Grid / Pills */}
            {activeBinding && keyformEntries.length > 0 && (
              <div className="space-y-1.5">
                <div className="flex items-baseline justify-between text-[11px]">
                  <span className="text-[var(--grey)]">
                    Keyform 关键点 ({keyformEntries.length})
                  </span>
                  <span className="num text-[10px] text-[var(--muted)]">
                    {exactMatchedKfIdx !== null
                      ? `已锁定 #${exactMatchedKfIdx}`
                      : '插值中（点击吸附）'}
                  </span>
                </div>

                {is2DBinding ? (
                  <div
                    className="grid gap-1"
                    style={{ gridTemplateColumns: `repeat(${gridCols2D}, minmax(0, 1fr))` }}
                  >
                    {keyformEntries.map((entry) => {
                      const isExact = exactMatchedKfIdx === entry.flatIndex;
                      const isSelected = safeKeyformIndex === entry.flatIndex;
                      return (
                        <button
                          key={entry.flatIndex}
                          type="button"
                          onClick={() =>
                            onSelectKeyform(safeBindingIndex, entry.flatIndex, entry.paramPatch)
                          }
                          className={`h-7 px-1 border num text-[10px] cursor-pointer transition-colors truncate ${
                            isExact
                              ? 'border-[var(--ink)] bg-[var(--ink)] text-white font-bold'
                              : isSelected
                                ? 'border-[var(--ink)] bg-[var(--soft)] text-[var(--ink)] font-medium'
                                : 'border-[var(--line)] bg-paper text-[var(--grey)] hover:border-[var(--ink)] hover:text-[var(--ink)]'
                          }`}
                          title={activeBinding.paramIds
                            .map((pid, i) => `${pid} = ${entry.values[i]}`)
                            .join(', ')}
                        >
                          {entry.label}
                        </button>
                      );
                    })}
                  </div>
                ) : (
                  <div className="flex flex-wrap gap-1">
                    {keyformEntries.map((entry) => {
                      const isExact = exactMatchedKfIdx === entry.flatIndex;
                      const isSelected = safeKeyformIndex === entry.flatIndex;
                      return (
                        <button
                          key={entry.flatIndex}
                          type="button"
                          onClick={() =>
                            onSelectKeyform(safeBindingIndex, entry.flatIndex, entry.paramPatch)
                          }
                          className={`h-7 px-2.5 border num text-[11px] cursor-pointer transition-colors ${
                            isExact
                              ? 'border-[var(--ink)] bg-[var(--ink)] text-white font-bold'
                              : isSelected
                                ? 'border-[var(--ink)] bg-[var(--soft)] text-[var(--ink)] font-medium'
                                : 'border-[var(--line)] bg-paper text-[var(--grey)] hover:border-[var(--ink)] hover:text-[var(--ink)]'
                          }`}
                        >
                          {entry.label}
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>
            )}

            {/* RotationDeformer Keyform Sliders */}
            {selectedNode.type === 'rotation' && activeRotKf && (
              <div className="space-y-2.5 pt-2 border-t border-[var(--line)]">
                <div className="text-[11px] text-[var(--grey)]">
                  旋转关键帧变换（Keyform #{safeKeyformIndex}）
                </div>
                {(
                  [
                    { key: 'tx', label: '位移 X', min: -200, max: 200, step: 0.5, def: 0, unit: 'px' },
                    { key: 'ty', label: '位移 Y', min: -200, max: 200, step: 0.5, def: 0, unit: 'px' },
                    { key: 'angleDeg', label: '旋转角', min: -180, max: 180, step: 0.5, def: 0, unit: '°' },
                    { key: 'scaleX', label: '缩放 X', min: 0.1, max: 2.5, step: 0.01, def: 1, unit: '' },
                    { key: 'scaleY', label: '缩放 Y', min: 0.1, max: 2.5, step: 0.01, def: 1, unit: '' },
                  ] as const
                ).map((field) => {
                  const rawVal = activeRotKf[field.key];
                  const sliderMin = Math.min(field.min, Math.floor(rawVal - 10));
                  const sliderMax = Math.max(field.max, Math.ceil(rawVal + 10));
                  return (
                    <div key={field.key}>
                      <div className="flex items-baseline justify-between text-[11px] mb-0.5">
                        <span className="text-[var(--ink)]">{field.label}</span>
                        <span className="num text-[11px] text-[var(--grey)]">
                          {rawVal.toFixed(field.step >= 0.5 ? 1 : 2)}
                          {field.unit}
                        </span>
                      </div>
                      <SwissSlider
                        min={sliderMin}
                        max={sliderMax}
                        step={field.step}
                        value={rawVal}
                        onChange={(nextVal) => ensureSnappedAndUpdateRotation({ [field.key]: nextVal })}
                        onDoubleClick={() => ensureSnappedAndUpdateRotation({ [field.key]: field.def })}
                      />
                    </div>
                  );
                })}
              </div>
            )}

            {/* WarpDeformer Live Drag Hint + Quick Scale/Reset */}
            {selectedNode.type === 'warp' && activeBinding && (
              <div className="space-y-2.5 pt-2 border-t border-[var(--line)]">
                <div className="border border-[var(--ink)] bg-[var(--soft)] px-2.5 py-2 text-[11px] text-[var(--ink)] leading-relaxed">
                  在画布上直接拖动黑色控制点修改当前 Keyform 顶点形态
                </div>
                <div className="grid grid-cols-3 gap-1.5">
                  <button
                    type="button"
                    onClick={() => {
                      if (exactMatchedKfIdx !== safeKeyformIndex && keyformEntries[safeKeyformIndex]) {
                        onSelectKeyform(
                          safeBindingIndex,
                          safeKeyformIndex,
                          keyformEntries[safeKeyformIndex].paramPatch
                        );
                      }
                      onScaleWarpKeyform(selectedNode.id, safeBindingIndex, safeKeyformIndex, 0.92);
                    }}
                    className="h-7 border border-[var(--line)] hover:border-[var(--ink)] bg-paper hover:bg-[var(--soft)] text-[11px] text-[var(--ink)] cursor-pointer transition-colors"
                  >
                    缩小 92%
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      if (exactMatchedKfIdx !== safeKeyformIndex && keyformEntries[safeKeyformIndex]) {
                        onSelectKeyform(
                          safeBindingIndex,
                          safeKeyformIndex,
                          keyformEntries[safeKeyformIndex].paramPatch
                        );
                      }
                      onScaleWarpKeyform(selectedNode.id, safeBindingIndex, safeKeyformIndex, 1.08);
                    }}
                    className="h-7 border border-[var(--line)] hover:border-[var(--ink)] bg-paper hover:bg-[var(--soft)] text-[11px] text-[var(--ink)] cursor-pointer transition-colors"
                  >
                    放大 108%
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      onResetCurrentKeyform(selectedNode.id, safeBindingIndex, safeKeyformIndex)
                    }
                    className="h-7 border border-[var(--line)] hover:border-[var(--ink)] bg-paper hover:bg-[var(--soft)] text-[11px] text-[var(--ink)] cursor-pointer transition-colors"
                  >
                    重置关键帧
                  </button>
                </div>
              </div>
            )}

            {/* RotationDeformer Keyform Reset */}
            {selectedNode.type === 'rotation' && activeBinding && (
              <div className="pt-1">
                <button
                  type="button"
                  onClick={() =>
                    onResetCurrentKeyform(selectedNode.id, safeBindingIndex, safeKeyformIndex)
                  }
                  className="w-full h-7 border border-[var(--line)] hover:border-[var(--ink)] bg-paper hover:bg-[var(--soft)] text-[11px] text-[var(--ink)] cursor-pointer transition-colors"
                >
                  重置当前 Keyform
                </button>
              </div>
            )}
          </>
        ) : (
          <div className="py-6 text-center text-[11px] text-[var(--muted)]">
            点击上方树节点查看并编辑变形器
          </div>
        )}

        {/* Global Deformer Actions: Reset All + Export rig.json */}
        <div className="pt-2.5 border-t border-[var(--line)] grid grid-cols-2 gap-1.5">
          <button
            type="button"
            onClick={onResetAllDeformers}
            className="h-8 border border-[var(--line)] hover:border-[var(--ink)] bg-paper hover:bg-[var(--soft)] text-[11px] text-[var(--ink)] cursor-pointer transition-colors"
          >
            重置全部变形器
          </button>
          <button
            type="button"
            onClick={onExportRigJson}
            className="h-8 bg-[var(--ink)] text-white hover:opacity-85 text-[11px] font-medium cursor-pointer transition-opacity"
          >
            导出 rig.json
          </button>
        </div>
      </div>
    </div>
  );
}
