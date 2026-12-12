import { useEffect, useMemo, useState, type DragEvent } from 'react';
import type {
  ArtMeshNode,
  DeformerNode,
  DeformerTree,
  MeshParamBinding,
  RotationKeyform,
} from '../types/deformerTree';
import {
  PARAM_DEFINITIONS,
  type Live2DPartMeta,
  type ParamId,
  type ParamValues,
} from '../types/live2d';
import { isDescendantDeformer } from '../utils/deformerOps';
import {
  enumerateBindingKeyforms,
  findMatchingKeyformIndex,
  get2DBindingMeta,
  getParamShortLabel,
} from '../utils/keyformHelpers';
import type { DeformerSelection, MeshBrushConfig } from './Live2DStage';
import { KeyformXYPad } from './KeyformXYPad';
import { SwissSlider } from './SwissSlider';
import { SwissSelect } from './SwissSelect';

export type SaveStatus = 'idle' | 'saving' | 'saved' | 'error';

interface DeformerPanelProps {
  tree: DeformerTree | null;
  parts: Live2DPartMeta[];
  params: ParamValues;
  selection: DeformerSelection | null;
  selectedBindingIndex: number;
  selectedKeyformIndex: number;
  selectedMeshBindingIndex: number;
  selectedMeshKeyformIndex: number;
  brushConfig: MeshBrushConfig;
  showOverlay: boolean;
  treeVersion: number;
  canUndo: boolean;
  canRedo: boolean;
  undoCount: number;
  redoCount: number;
  isDeformerDirty: boolean;
  saveStatus: SaveStatus;
  saveMessage: string;
  onDismissSaveMessage: () => void;
  onUndo: () => void;
  onRedo: () => void;
  onSaveToDisk: () => void;
  onSelect: (selection: DeformerSelection) => void;
  onSelectBinding: (index: number) => void;
  onSelectKeyform: (
    bindingIndex: number,
    keyformIndex: number,
    paramPatch: Partial<ParamValues>
  ) => void;
  onSelectMeshBinding: (bindingIndex: number) => void;
  onSelectMeshKeyform: (
    bindingIndex: number,
    keyformIndex: number,
    paramPatch: Partial<ParamValues>
  ) => void;
  onEnsureMeshSculptBinding: (partId: string, paramIds: ParamId[]) => void;
  onResetMeshKeyform: (partId: string, bindingIndex: number, keyformIndex: number) => void;
  onBrushConfigChange: (patch: Partial<MeshBrushConfig>) => void;
  onToggleOverlay: () => void;
  onCreateDeformer: (opts: {
    type: 'rotation' | 'warp';
    parentId: string | null;
    nameZh: string;
    paramId?: ParamId;
  }) => void;
  onDeleteDeformer: (deformerId: string) => void;
  onReparentDeformer: (deformerId: string, newParentId: string | null) => void;
  onReparentArtMesh: (partId: string, newParentDeformerId: string | null) => void;
  onMoveArtMeshDrawOrder: (partId: string, direction: 'up' | 'down' | 'top' | 'bottom') => void;
  onSetArtMeshDrawOrder: (partId: string, newOrder: number) => void;
  onAddDeformerBinding: (deformerId: string, paramIds: ParamId[]) => void;
  onRemoveDeformerBinding: (deformerId: string, bindingIndex: number) => void;
  onBeginGestureUndo: () => void;
  onEndGestureUndo: () => void;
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
  enableGlue?: boolean;
  onToggleGlobalGlue?: () => void;
  onToggleGlue?: (glueId: string) => void;
  onSetGlueIntensity?: (glueId: string, intensity: number) => void;
  onAddGlue?: (partA: string, partB: string) => { ok: boolean; message?: string } | void;
  onRemoveGlue?: (glueId: string) => void;
  onChangeParamXY?: (paramX: ParamId, valX: number, paramY: ParamId, valY: number) => void;
  onSynthesize4Corners?: (
    target:
      | { kind: 'deformer'; deformerId: string; bindingIndex: number }
      | { kind: 'mesh'; partId: string; bindingIndex: number }
  ) => void;
}

type UnifiedTreeRow =
  | {
      kind: 'deformer';
      node: DeformerNode;
      depth: number;
      hasChildren: boolean;
      directMeshCount: number;
    }
  | {
      kind: 'mesh';
      mesh: ArtMeshNode;
      partMeta: Live2DPartMeta | undefined;
      depth: number;
    };

type DragPayload =
  | { kind: 'deformer'; id: string }
  | { kind: 'mesh'; partId: string };

type DropTarget = { kind: 'root' } | { kind: 'deformer'; id: string } | null;

function isFullMeshSculptBinding(binding: MeshParamBinding, vertCount: number): boolean {
  if (binding.gridCols !== undefined || binding.gridRows !== undefined) return false;
  if (binding.keyforms.length === 0) return false;
  return binding.keyforms.every(
    (kf) =>
      Array.isArray(kf.dx) &&
      kf.dx.length === vertCount &&
      Array.isArray(kf.dy) &&
      kf.dy.length === vertCount
  );
}

export function DeformerPanel({
  tree,
  parts,
  params,
  selection,
  selectedBindingIndex,
  selectedKeyformIndex,
  selectedMeshBindingIndex,
  selectedMeshKeyformIndex,
  brushConfig,
  showOverlay,
  treeVersion,
  canUndo,
  canRedo,
  undoCount,
  redoCount,
  isDeformerDirty,
  saveStatus,
  saveMessage,
  onDismissSaveMessage,
  onUndo,
  onRedo,
  onSaveToDisk,
  onSelect,
  onSelectBinding,
  onSelectKeyform,
  onSelectMeshBinding,
  onSelectMeshKeyform,
  onEnsureMeshSculptBinding,
  onResetMeshKeyform,
  onBrushConfigChange,
  onToggleOverlay,
  onCreateDeformer,
  onDeleteDeformer,
  onReparentDeformer,
  onReparentArtMesh,
  onMoveArtMeshDrawOrder,
  onSetArtMeshDrawOrder,
  onAddDeformerBinding,
  onRemoveDeformerBinding,
  onBeginGestureUndo,
  onEndGestureUndo,
  onUpdateRotationKeyform,
  onScaleWarpKeyform,
  onResetCurrentKeyform,
  onResetAllDeformers,
  onExportRigJson,
  enableGlue = true,
  onToggleGlobalGlue,
  onToggleGlue,
  onSetGlueIntensity,
  onAddGlue,
  onRemoveGlue,
  onChangeParamXY,
  onSynthesize4Corners,
}: DeformerPanelProps) {
  const [collapsedIds, setCollapsedIds] = useState<Record<string, boolean>>({});
  const [searchQuery, setSearchQuery] = useState('');
  const [showArtMeshes, setShowArtMeshes] = useState(true);

  // Quick-create deformer inline strip state
  const [createMode, setCreateMode] = useState<'rotation' | 'warp' | null>(null);
  const [createName, setCreateName] = useState('');
  const [createParamId, setCreateParamId] = useState<ParamId | ''>('');

  // Inline "+ 添加参数绑定" state for deformer inspector
  const [showAddBindingPicker, setShowAddBindingPicker] = useState(false);
  const [addBindingParam1, setAddBindingParam1] = useState<ParamId>('ParamAngleX');
  const [addBindingParam2, setAddBindingParam2] = useState<ParamId | ''>('');

  // Inline "+ 绑定参数形态" state for ArtMesh sculpt inspector
  const [showMeshBindingPicker, setShowMeshBindingPicker] = useState(false);
  const [meshBindingParam, setMeshBindingParam] = useState<ParamId>('ParamAngleX');

  // Glue add row state
  const [gluePartA, setGluePartA] = useState<string>('');
  const [gluePartB, setGluePartB] = useState<string>('');
  const [glueFeedback, setGlueFeedback] = useState<string>('');

  // Drag-and-drop state
  const [dragPayload, setDragPayload] = useState<DragPayload | null>(null);
  const [dropTarget, setDropTarget] = useState<DropTarget>(null);

  const partMetaMap = useMemo(() => {
    const map = new Map<string, Live2DPartMeta>();
    for (const p of parts) map.set(p.id, p);
    return map;
  }, [parts]);

  // Build parent -> children adjacency and direct bound ArtMesh lookup
  const { childrenMap, directMeshMap, rootMeshes, nodeMap, meshNodeMap, roots } = useMemo(() => {
    const cMap = new Map<string, DeformerNode[]>();
    const mMap = new Map<string, ArtMeshNode[]>();
    const rMeshes: ArtMeshNode[] = [];
    const nMap = new Map<string, DeformerNode>();
    const amMap = new Map<string, ArtMeshNode>();
    const rootNodes: DeformerNode[] = [];

    if (!tree) {
      return {
        childrenMap: cMap,
        directMeshMap: mMap,
        rootMeshes: rMeshes,
        nodeMap: nMap,
        meshNodeMap: amMap,
        roots: rootNodes,
      };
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
      amMap.set(am.partId, am);
      if (am.parentDeformerId && nMap.has(am.parentDeformerId)) {
        const arr = mMap.get(am.parentDeformerId);
        if (arr) arr.push(am);
        else mMap.set(am.parentDeformerId, [am]);
      } else {
        rMeshes.push(am);
      }
    }

    return {
      childrenMap: cMap,
      directMeshMap: mMap,
      rootMeshes: rMeshes,
      nodeMap: nMap,
      meshNodeMap: amMap,
      roots: rootNodes,
    };
  }, [tree, treeVersion]);

  // Flatten visible unified hierarchy rows respecting collapse state, search filter & showArtMeshes
  const visibleRows = useMemo<UnifiedTreeRow[]>(() => {
    if (!tree) return [];
    const q = searchQuery.trim().toLowerCase();
    if (q) {
      const rows: UnifiedTreeRow[] = [];
      for (const d of tree.deformers) {
        const zh = (d.nameZh ?? '').toLowerCase();
        if (d.id.toLowerCase().includes(q) || d.name.toLowerCase().includes(q) || zh.includes(q)) {
          const directMeshes = directMeshMap.get(d.id) ?? [];
          rows.push({
            kind: 'deformer',
            node: d,
            depth: 0,
            hasChildren: (childrenMap.get(d.id)?.length ?? 0) > 0 || (showArtMeshes && directMeshes.length > 0),
            directMeshCount: directMeshes.length,
          });
        }
      }
      if (showArtMeshes) {
        for (const am of tree.artMeshes) {
          const pm = partMetaMap.get(am.partId);
          const zh = (pm?.nameZh ?? '').toLowerCase();
          if (am.partId.toLowerCase().includes(q) || zh.includes(q)) {
            rows.push({
              kind: 'mesh',
              mesh: am,
              partMeta: pm,
              depth: 0,
            });
          }
        }
      }
      return rows;
    }

    const rows: UnifiedTreeRow[] = [];
    const visited = new Set<string>();
    const walk = (node: DeformerNode, depth: number) => {
      if (visited.has(node.id)) return;
      visited.add(node.id);
      const kids = childrenMap.get(node.id) ?? [];
      const meshes = directMeshMap.get(node.id) ?? [];
      const hasChildren = kids.length > 0 || (showArtMeshes && meshes.length > 0);
      rows.push({
        kind: 'deformer',
        node,
        depth,
        hasChildren,
        directMeshCount: meshes.length,
      });
      if (!collapsedIds[node.id]) {
        for (const child of kids) {
          walk(child, depth + 1);
        }
        if (showArtMeshes) {
          for (const am of meshes) {
            rows.push({
              kind: 'mesh',
              mesh: am,
              partMeta: partMetaMap.get(am.partId),
              depth: depth + 1,
            });
          }
        }
      }
    };
    for (const r of roots) walk(r, 0);
    if (showArtMeshes) {
      for (const am of rootMeshes) {
        rows.push({
          kind: 'mesh',
          mesh: am,
          partMeta: partMetaMap.get(am.partId),
          depth: 0,
        });
      }
    }
    return rows;
  }, [
    tree,
    treeVersion,
    searchQuery,
    showArtMeshes,
    childrenMap,
    directMeshMap,
    rootMeshes,
    roots,
    collapsedIds,
    partMetaMap,
  ]);

  const selectedDeformerId = selection?.kind === 'deformer' ? selection.id : null;
  const selectedMeshPartId = selection?.kind === 'mesh' ? selection.partId : null;

  const selectedNode = useMemo(
    () => (selectedDeformerId ? nodeMap.get(selectedDeformerId) ?? null : null),
    [selectedDeformerId, nodeMap, treeVersion]
  );

  const selectedMeshNode = useMemo(
    () => (selectedMeshPartId ? meshNodeMap.get(selectedMeshPartId) ?? null : null),
    [selectedMeshPartId, meshNodeMap, treeVersion]
  );

  const selectedPartMeta = useMemo(
    () => (selectedMeshPartId ? partMetaMap.get(selectedMeshPartId) ?? null : null),
    [selectedMeshPartId, partMetaMap]
  );

  // Deformer inspector active binding & keyform state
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

  // ArtMesh sculpt inspector bindings & keyform state
  const meshVertDims = useMemo(() => {
    if (!selectedPartMeta) return { cols: 2, rows: 2, vertCount: 9 };
    const cols = Math.max(2, selectedPartMeta.meshCols);
    const rows = Math.max(2, selectedPartMeta.meshRows);
    return { cols, rows, vertCount: (cols + 1) * (rows + 1) };
  }, [selectedPartMeta]);

  const meshSculptBindings = useMemo(() => {
    if (!selectedMeshNode) return [];
    const list: { bindingIndex: number; binding: MeshParamBinding }[] = [];
    for (let i = 0; i < selectedMeshNode.bindings.length; i++) {
      const b = selectedMeshNode.bindings[i];
      if (isFullMeshSculptBinding(b, meshVertDims.vertCount)) {
        list.push({ bindingIndex: i, binding: b });
      }
    }
    return list;
  }, [selectedMeshNode, meshVertDims.vertCount, treeVersion]);

  const activeMeshSculptEntry = useMemo(() => {
    const exact = meshSculptBindings.find((e) => e.bindingIndex === selectedMeshBindingIndex);
    return exact ?? meshSculptBindings[0] ?? null;
  }, [meshSculptBindings, selectedMeshBindingIndex]);

  const meshKeyformEntries = useMemo(() => {
    if (!activeMeshSculptEntry) return [];
    return enumerateBindingKeyforms(
      activeMeshSculptEntry.binding.paramIds,
      activeMeshSculptEntry.binding.keyValues
    );
  }, [activeMeshSculptEntry]);

  const exactMatchedMeshKfIdx = useMemo(() => {
    if (!activeMeshSculptEntry) return null;
    return findMatchingKeyformIndex(
      activeMeshSculptEntry.binding.paramIds,
      activeMeshSculptEntry.binding.keyValues,
      params
    );
  }, [activeMeshSculptEntry, params]);

  const safeMeshKeyformIndex = useMemo(() => {
    if (meshKeyformEntries.length === 0) return 0;
    if (exactMatchedMeshKfIdx !== null && exactMatchedMeshKfIdx < meshKeyformEntries.length) {
      return exactMatchedMeshKfIdx;
    }
    return Math.max(0, Math.min(meshKeyformEntries.length - 1, selectedMeshKeyformIndex));
  }, [meshKeyformEntries.length, exactMatchedMeshKfIdx, selectedMeshKeyformIndex]);

  // Expand ancestor path whenever selection changes programmatically
  useEffect(() => {
    if (!selection) return;
    let cur: string | null =
      selection.kind === 'deformer'
        ? nodeMap.get(selection.id)?.parentId ?? null
        : meshNodeMap.get(selection.partId)?.parentDeformerId ?? null;
    const toExpand: string[] = [];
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
  }, [selection, nodeMap, meshNodeMap]);

  // Valid parent deformer choices for selected deformer dropdown (excludes self & descendants)
  const validDeformerParents = useMemo(() => {
    if (!tree || !selectedNode) return [];
    return tree.deformers.filter(
      (d) => d.id !== selectedNode.id && !isDescendantDeformer(tree, d.id, selectedNode.id)
    );
  }, [tree, selectedNode, treeVersion]);

  // Drag-and-drop validation helper
  const canDropOnDeformer = (payload: DragPayload | null, targetDeformerId: string): boolean => {
    if (!payload || !tree) return false;
    if (payload.kind === 'deformer') {
      if (payload.id === targetDeformerId) return false;
      const src = nodeMap.get(payload.id);
      if (src?.parentId === targetDeformerId) return false;
      if (isDescendantDeformer(tree, targetDeformerId, payload.id)) return false;
      return true;
    }
    const mesh = meshNodeMap.get(payload.partId);
    return mesh?.parentDeformerId !== targetDeformerId;
  };

  const canDropOnRoot = (payload: DragPayload | null): boolean => {
    if (!payload) return false;
    if (payload.kind === 'deformer') {
      return (nodeMap.get(payload.id)?.parentId ?? null) !== null;
    }
    return (meshNodeMap.get(payload.partId)?.parentDeformerId ?? null) !== null;
  };

  const handleDragStartDeformer = (id: string, e: DragEvent) => {
    e.dataTransfer.effectAllowed = 'move';
    e.dataTransfer.setData('text/plain', `deformer:${id}`);
    setDragPayload({ kind: 'deformer', id });
  };

  const handleDragStartMesh = (partId: string, e: DragEvent) => {
    e.dataTransfer.effectAllowed = 'move';
    e.dataTransfer.setData('text/plain', `mesh:${partId}`);
    setDragPayload({ kind: 'mesh', partId });
  };

  const handleDragEnd = () => {
    setDragPayload(null);
    setDropTarget(null);
  };

  const handleRootDragOver = (e: DragEvent) => {
    if (!canDropOnRoot(dragPayload)) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = 'move';
    if (dropTarget?.kind !== 'root') setDropTarget({ kind: 'root' });
  };

  const handleRootDrop = (e: DragEvent) => {
    e.preventDefault();
    if (dragPayload && canDropOnRoot(dragPayload)) {
      if (dragPayload.kind === 'deformer') onReparentDeformer(dragPayload.id, null);
      else onReparentArtMesh(dragPayload.partId, null);
    }
    setDragPayload(null);
    setDropTarget(null);
  };

  const handleDeformerDragOver = (targetId: string, e: DragEvent) => {
    if (!canDropOnDeformer(dragPayload, targetId)) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = 'move';
    if (dropTarget?.kind !== 'deformer' || dropTarget.id !== targetId) {
      setDropTarget({ kind: 'deformer', id: targetId });
    }
  };

  const handleDeformerDrop = (targetId: string, e: DragEvent) => {
    e.preventDefault();
    if (dragPayload && canDropOnDeformer(dragPayload, targetId)) {
      if (dragPayload.kind === 'deformer') onReparentDeformer(dragPayload.id, targetId);
      else onReparentArtMesh(dragPayload.partId, targetId);
    }
    setDragPayload(null);
    setDropTarget(null);
  };

  const openCreateStrip = (type: 'rotation' | 'warp') => {
    if (createMode === type) {
      setCreateMode(null);
      return;
    }
    setCreateMode(type);
    setCreateName(type === 'rotation' ? '自定义旋转' : '自定义曲面');
    setCreateParamId('');
  };

  const submitCreateDeformer = () => {
    if (!createMode) return;
    const parentId =
      selection?.kind === 'deformer'
        ? selection.id
        : selection?.kind === 'mesh'
          ? (meshNodeMap.get(selection.partId)?.parentDeformerId ?? null)
          : null;
    onCreateDeformer({
      type: createMode,
      parentId,
      nameZh: createName.trim() || (createMode === 'rotation' ? '自定义旋转' : '自定义曲面'),
      paramId: createParamId || undefined,
    });
    setCreateMode(null);
    setCreateName('');
    setCreateParamId('');
  };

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
  const deformer2DMeta = activeBinding ? get2DBindingMeta(activeBinding) : null;

  const activeMeshBindingForXY = activeMeshSculptEntry
    ? { bindingIndex: activeMeshSculptEntry.bindingIndex, binding: activeMeshSculptEntry.binding }
    : selectedMeshNode && selectedMeshNode.bindings[selectedMeshBindingIndex]
      ? { bindingIndex: selectedMeshBindingIndex, binding: selectedMeshNode.bindings[selectedMeshBindingIndex] }
      : null;
  const mesh2DMeta = activeMeshBindingForXY ? get2DBindingMeta(activeMeshBindingForXY.binding) : null;

  const glues = tree.glues ?? [];
  const totalGluePairs = glues.reduce((sum, g) => sum + g.pairs.length, 0);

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

  const createParentLabel =
    selection?.kind === 'deformer'
      ? (nodeMap.get(selection.id)?.nameZh || selection.id)
      : selection?.kind === 'mesh' && meshNodeMap.get(selection.partId)?.parentDeformerId
        ? (nodeMap.get(meshNodeMap.get(selection.partId)!.parentDeformerId!)?.nameZh ||
          meshNodeMap.get(selection.partId)!.parentDeformerId!)
        : '根级';

  return (
    <div className="flex-1 flex flex-col min-h-0">
      {/* TOP COMPACT ACTION BAR: Undo/Redo, Quick Create, Save to Disk + Export JSON */}
      <div className="px-3 py-2 border-b border-[var(--line)] space-y-1.5 shrink-0 bg-paper">
        {/* Row 1: Undo / Redo + Quick Create */}
        <div className="grid grid-cols-4 gap-1">
          <button
            type="button"
            disabled={!canUndo}
            onClick={onUndo}
            title={`撤销 (Ctrl/Cmd+Z)${undoCount > 0 ? ` · ${undoCount} 步` : ''}`}
            className={`h-7 px-1 border text-[11px] transition-colors flex items-center justify-center gap-0.5 ${
              canUndo
                ? 'border-[var(--line)] hover:border-[var(--ink)] bg-paper hover:bg-[var(--soft)] text-[var(--ink)] cursor-pointer'
                : 'border-[var(--line)]/60 bg-[var(--soft)]/50 text-[var(--muted)] cursor-not-allowed'
            }`}
          >
            <span>↶</span>
            <span>撤销</span>
          </button>
          <button
            type="button"
            disabled={!canRedo}
            onClick={onRedo}
            title={`重做 (Ctrl/Cmd+Shift+Z)${redoCount > 0 ? ` · ${redoCount} 步` : ''}`}
            className={`h-7 px-1 border text-[11px] transition-colors flex items-center justify-center gap-0.5 ${
              canRedo
                ? 'border-[var(--line)] hover:border-[var(--ink)] bg-paper hover:bg-[var(--soft)] text-[var(--ink)] cursor-pointer'
                : 'border-[var(--line)]/60 bg-[var(--soft)]/50 text-[var(--muted)] cursor-not-allowed'
            }`}
          >
            <span>↷</span>
            <span>重做</span>
          </button>
          <button
            type="button"
            onClick={() => openCreateStrip('rotation')}
            title="新建旋转变形器"
            className={`h-7 px-1 border text-[11px] cursor-pointer transition-colors ${
              createMode === 'rotation'
                ? 'border-[var(--ink)] bg-[var(--ink)] text-white font-medium'
                : 'border-[var(--line)] hover:border-[var(--ink)] bg-paper hover:bg-[var(--soft)] text-[var(--ink)]'
            }`}
          >
            + 旋转
          </button>
          <button
            type="button"
            onClick={() => openCreateStrip('warp')}
            title="新建曲面变形器"
            className={`h-7 px-1 border text-[11px] cursor-pointer transition-colors ${
              createMode === 'warp'
                ? 'border-[var(--ink)] bg-[var(--ink)] text-white font-medium'
                : 'border-[var(--line)] hover:border-[var(--ink)] bg-paper hover:bg-[var(--soft)] text-[var(--ink)]'
            }`}
          >
            + 曲面
          </button>
        </div>

        {/* Row 2: Save to Disk CTA + Export JSON */}
        <div className="flex items-center gap-1">
          <button
            type="button"
            disabled={saveStatus === 'saving'}
            onClick={onSaveToDisk}
            className={`flex-1 h-7 px-2 bg-[var(--ink)] text-white text-[11px] font-medium transition-opacity flex items-center justify-center gap-1.5 ${
              saveStatus === 'saving' ? 'opacity-65 cursor-wait' : 'hover:opacity-85 cursor-pointer'
            }`}
          >
            {isDeformerDirty && saveStatus !== 'saving' && (
              <span
                className="w-1.5 h-1.5 bg-white inline-block shrink-0"
                title="有未保存的修改"
              />
            )}
            <span>{saveStatus === 'saving' ? '保存中...' : '保存到磁盘'}</span>
          </button>
          <button
            type="button"
            onClick={onExportRigJson}
            className="h-7 px-2 border border-[var(--line)] hover:border-[var(--ink)] bg-paper hover:bg-[var(--soft)] text-[11px] text-[var(--ink)] cursor-pointer transition-colors shrink-0"
            title="下载完整 rig.json"
          >
            导出 JSON
          </button>
        </div>

        {/* Save Feedback Banner */}
        {saveMessage && (saveStatus === 'saved' || saveStatus === 'error') && (
          <div
            className={`px-2 py-1.5 border text-[10px] leading-snug flex items-start justify-between gap-1.5 ${
              saveStatus === 'saved'
                ? 'border-[var(--ink)] bg-[var(--soft)] text-[var(--ink)]'
                : 'border-[var(--ink)] bg-[var(--ink)] text-white'
            }`}
          >
            <span>{saveMessage}</span>
            <button
              type="button"
              onClick={onDismissSaveMessage}
              className="shrink-0 opacity-75 hover:opacity-100 cursor-pointer leading-none px-0.5"
              aria-label="关闭提示"
            >
              ×
            </button>
          </div>
        )}

        {/* Compact Inline Create Deformer Strip */}
        {createMode && (
          <div className="border border-[var(--ink)] bg-[var(--soft)] p-2 space-y-1.5">
            <div className="flex items-center justify-between text-[10px] text-[var(--grey)]">
              <span className="font-bold text-[var(--ink)]">
                {createMode === 'rotation' ? '↻ 新建旋转变形器' : '⊞ 新建曲面变形器'}
              </span>
              <span className="truncate max-w-[110px]" title={`父级：${createParentLabel}`}>
                父级：{createParentLabel}
              </span>
            </div>
            <input
              type="text"
              value={createName}
              onChange={(e) => setCreateName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') submitCreateDeformer();
                if (e.key === 'Escape') setCreateMode(null);
              }}
              placeholder="输入变形器名称..."
              className="w-full h-7 px-2 bg-paper border border-[var(--line)] focus:border-[var(--ink)] focus:outline-none text-[11px]"
              autoFocus
            />
            <SwissSelect
              value={createParamId}
              onChange={(val) => setCreateParamId(val as ParamId | '')}
              ariaLabel="选择初始参数绑定"
              className="w-full h-7 px-2 text-[11px]"
              options={[
                { value: '', label: '初始绑定：无（静态形态）' },
                ...PARAM_DEFINITIONS.map((p) => ({
                  value: p.id,
                  label: `绑定：${p.labelZh} (${p.id})`,
                })),
              ]}
            />
            <div className="grid grid-cols-2 gap-1">
              <button
                type="button"
                onClick={submitCreateDeformer}
                className="h-6 bg-[var(--ink)] text-white text-[11px] font-medium hover:opacity-85 cursor-pointer"
              >
                创建
              </button>
              <button
                type="button"
                onClick={() => setCreateMode(null)}
                className="h-6 border border-[var(--line)] hover:border-[var(--ink)] bg-paper text-[11px] text-[var(--grey)] hover:text-[var(--ink)] cursor-pointer"
              >
                取消
              </button>
            </div>
          </div>
        )}

        {/* Row 3: Search + Overlay Toggle + Show ArtMeshes Filter */}
        <div className="flex items-center gap-1 pt-0.5">
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="搜索变形器或部件..."
            className="flex-1 min-w-0 h-6 px-2 bg-[var(--soft)] border border-[var(--line)] focus:border-[var(--ink)] focus:bg-paper focus:outline-none text-[11px]"
          />
          <button
            type="button"
            onClick={() => setShowArtMeshes((v) => !v)}
            title="在层级树中显示/隐藏 ArtMesh 部件"
            className={`px-1.5 h-6 border text-[10px] cursor-pointer transition-colors shrink-0 ${
              showArtMeshes
                ? 'border-[var(--ink)] bg-[var(--ink)] text-white'
                : 'border-[var(--line)] bg-paper text-[var(--grey)] hover:border-[var(--ink)] hover:text-[var(--ink)]'
            }`}
          >
            显示部件
          </button>
          <button
            type="button"
            onClick={onToggleOverlay}
            title="显示/隐藏画布交互网格"
            className={`px-1.5 h-6 border text-[10px] cursor-pointer transition-colors shrink-0 ${
              showOverlay
                ? 'border-[var(--ink)] bg-[var(--ink)] text-white'
                : 'border-[var(--line)] bg-paper text-[var(--grey)] hover:border-[var(--ink)] hover:text-[var(--ink)]'
            }`}
          >
            网格
          </button>
        </div>
      </div>

      {/* ROOT DROP ZONE */}
      <div
        onDragOver={handleRootDragOver}
        onDragLeave={() => {
          if (dropTarget?.kind === 'root') setDropTarget(null);
        }}
        onDrop={handleRootDrop}
        className={`px-3 py-1 border-b text-[10px] flex items-center justify-between transition-colors shrink-0 ${
          dropTarget?.kind === 'root'
            ? 'border-b-[var(--ink)] bg-[var(--ink)] text-white font-medium'
            : dragPayload && canDropOnRoot(dragPayload)
              ? 'border-b-[var(--ink)] bg-[var(--soft)] text-[var(--ink)]'
              : 'border-b-[var(--line)] bg-[var(--soft)]/40 text-[var(--muted)]'
        }`}
      >
        <span>拖放节点至此设为根级</span>
        <span className="num">
          {tree.deformers.length}D · {tree.artMeshes.length}M
        </span>
      </div>

      {/* UPPER HALF: UNIFIED DRAG-AND-DROP TREE (Deformers + Child ArtMeshes) */}
      <div className="h-[34%] min-h-[132px] max-h-[245px] overflow-y-auto border-b border-[var(--line)] divide-y divide-[var(--line)]/50 shrink-0">
        {visibleRows.map((row) => {
          if (row.kind === 'deformer') {
            const { node, depth, hasChildren, directMeshCount } = row;
            const isSelected = selection?.kind === 'deformer' && selection.id === node.id;
            const isCollapsed = Boolean(collapsedIds[node.id]);
            const isDropHighlight = dropTarget?.kind === 'deformer' && dropTarget.id === node.id;
            const isDragged = dragPayload?.kind === 'deformer' && dragPayload.id === node.id;
            const icon = node.type === 'rotation' ? '↻' : '⊞';
            return (
              <div
                key={`d-${node.id}`}
                draggable
                onDragStart={(e) => handleDragStartDeformer(node.id, e)}
                onDragEnd={handleDragEnd}
                onDragOver={(e) => handleDeformerDragOver(node.id, e)}
                onDragLeave={() => {
                  if (dropTarget?.kind === 'deformer' && dropTarget.id === node.id) {
                    setDropTarget(null);
                  }
                }}
                onDrop={(e) => handleDeformerDrop(node.id, e)}
                onClick={() => onSelect({ kind: 'deformer', id: node.id })}
                style={{ paddingLeft: `${6 + depth * 11}px` }}
                className={`group pr-2 py-1 flex items-center justify-between gap-1 cursor-pointer transition-colors ${
                  isDropHighlight
                    ? 'bg-[var(--soft)] text-[var(--ink)] outline-2 -outline-offset-2 outline-[var(--ink)]'
                    : isSelected
                      ? 'bg-[var(--ink)] text-white'
                      : 'bg-paper text-[var(--ink)] hover:bg-[var(--soft)]'
                } ${isDragged ? 'opacity-45' : ''}`}
              >
                <div className="flex items-center gap-1 min-w-0">
                  {hasChildren && !searchQuery.trim() ? (
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        setCollapsedIds((prev) => ({ ...prev, [node.id]: !prev[node.id] }));
                      }}
                      className={`w-3.5 h-4 shrink-0 flex items-center justify-center text-[10px] cursor-pointer ${
                        isSelected && !isDropHighlight
                          ? 'text-white/80 hover:text-white'
                          : 'text-[var(--grey)] hover:text-[var(--ink)]'
                      }`}
                      title={isCollapsed ? '展开子节点' : '收起子节点'}
                    >
                      {isCollapsed ? '▸' : '▾'}
                    </button>
                  ) : (
                    <span className="w-3.5 h-4 shrink-0 inline-block" />
                  )}
                  <span
                    className={`text-[11px] shrink-0 leading-none ${
                      isSelected && !isDropHighlight ? 'text-white' : 'text-[var(--ink)]'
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
                      className={`num px-1 py-[0.5px] text-[9px] border ${
                        isSelected && !isDropHighlight
                          ? 'border-white/40 text-white'
                          : 'border-[var(--line)] bg-[var(--soft)] text-[var(--grey)]'
                      }`}
                      title={`直接绑定 ${directMeshCount} 个 ArtMesh`}
                    >
                      {directMeshCount}
                    </span>
                  )}
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      onDeleteDeformer(node.id);
                    }}
                    title="删除节点，子级自动上移"
                    aria-label="删除节点，子级自动上移"
                    className={`w-4 h-4 flex items-center justify-center text-[11px] leading-none cursor-pointer transition-opacity ${
                      isSelected && !isDropHighlight
                        ? 'text-white/75 hover:text-white opacity-100'
                        : 'text-[var(--muted)] hover:text-[var(--ink)] opacity-0 group-hover:opacity-100'
                    }`}
                  >
                    ×
                  </button>
                </div>
              </div>
            );
          }

          // ArtMesh child row
          const { mesh, partMeta, depth } = row;
          const isSelected = selection?.kind === 'mesh' && selection.partId === mesh.partId;
          const isDragged = dragPayload?.kind === 'mesh' && dragPayload.partId === mesh.partId;
          return (
            <div
              key={`m-${mesh.partId}`}
              draggable
              onDragStart={(e) => handleDragStartMesh(mesh.partId, e)}
              onDragEnd={handleDragEnd}
              onClick={() => onSelect({ kind: 'mesh', partId: mesh.partId })}
              style={{ paddingLeft: `${10 + depth * 11}px` }}
              className={`pr-2 py-1 flex items-center justify-between gap-1 cursor-pointer transition-colors ${
                isSelected
                  ? 'bg-[var(--ink)] text-white'
                  : 'bg-paper text-[var(--grey)] hover:bg-[var(--soft)] hover:text-[var(--ink)]'
              } ${isDragged ? 'opacity-45' : ''}`}
              title={`ArtMesh: ${mesh.partId}（可拖动至任意变形器）`}
            >
              <div className="flex items-center gap-1.5 min-w-0">
                <span className="text-[10px] shrink-0 leading-none opacity-80">◇</span>
                <span className="text-[11px] truncate">
                  {partMeta?.nameZh || mesh.partId}
                </span>
              </div>
              <span
                className={`num text-[9px] shrink-0 ${
                  isSelected ? 'text-white/75' : 'text-[var(--muted)]'
                }`}
              >
                {partMeta ? `${Math.max(2, partMeta.meshCols)}×${Math.max(2, partMeta.meshRows)}` : 'mesh'}
              </span>
            </div>
          );
        })}
        {visibleRows.length === 0 && (
          <div className="p-4 text-[11px] text-[var(--muted)] text-center">无匹配节点</div>
        )}
      </div>

      {/* LOWER HALF: SELECTED DEFORMER OR ARTMESH INSPECTOR */}
      <div className="flex-1 overflow-y-auto p-3 space-y-3 min-h-0">
        {selectedNode ? (
          <>
            {/* Deformer Metadata Header */}
            <div className="border border-[var(--line)] bg-[var(--soft)]/50 p-2.5 space-y-2">
              <div className="flex items-center justify-between gap-1.5">
                <div className="text-[12px] font-bold text-[var(--ink)] truncate">
                  {selectedNode.type === 'rotation' ? '↻' : '⊞'} {selectedNode.nameZh || selectedNode.name}
                </div>
                <span className="px-1.5 py-0.5 border border-[var(--ink)] text-[10px] text-[var(--ink)] shrink-0">
                  {selectedNode.type === 'rotation' ? '旋转' : '曲面'}
                </span>
              </div>

              <div className="text-[10px] text-[var(--grey)] num space-y-1">
                <div className="flex items-center justify-between gap-2">
                  <span>ID</span>
                  <span className="text-[var(--ink)] font-medium truncate">{selectedNode.id}</span>
                </div>

                {/* Parent Deformer Dropdown (accessible companion to DnD) */}
                <div className="flex items-center justify-between gap-2">
                  <span className="shrink-0">父节点</span>
                  <div className="flex-1 max-w-[170px]">
                    <SwissSelect
                      value={selectedNode.parentId ?? ''}
                      onChange={(val) => onReparentDeformer(selectedNode.id, val || null)}
                      ariaLabel="选择父节点"
                      className="w-full h-6 px-1.5 text-[10px]"
                      options={[
                        { value: '', label: '无（根节点）' },
                        ...validDeformerParents.map((d) => ({
                          value: d.id,
                          label: `${d.type === 'rotation' ? '↻' : '⊞'} ${d.nameZh || d.name}`,
                        })),
                      ]}
                    />
                  </div>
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

              <div className="flex items-center justify-between gap-1.5 pt-1.5 border-t border-[var(--line)]">
                <span className="text-[10px] text-[var(--grey)]">
                  绑定部件 ({boundMeshes.length})
                </span>
                <button
                  type="button"
                  onClick={() => onDeleteDeformer(selectedNode.id)}
                  title="删除节点，子级自动上移"
                  className="px-2 h-6 border border-[var(--line)] hover:border-[var(--ink)] bg-paper hover:bg-[var(--ink)] hover:text-white text-[10px] text-[var(--ink)] cursor-pointer transition-colors"
                >
                  删除变形器
                </button>
              </div>

              {boundMeshes.length > 0 ? (
                <div className="flex flex-wrap gap-1">
                  {boundMeshes.map((am) => {
                    const pm = partMetaMap.get(am.partId);
                    return (
                      <button
                        key={am.partId}
                        type="button"
                        onClick={() => onSelect({ kind: 'mesh', partId: am.partId })}
                        className="px-1.5 py-0.5 bg-paper border border-[var(--line)] hover:border-[var(--ink)] text-[10px] text-[var(--ink)] cursor-pointer transition-colors"
                        title={`点击选择部件 ${am.partId}`}
                      >
                        ◇ {pm ? pm.nameZh : am.partId}
                      </button>
                    );
                  })}
                </div>
              ) : (
                <div className="text-[10px] text-[var(--muted)]">仅驱动子变形器（无直接挂载网格）</div>
              )}
            </div>

            {/* Parameter Binding Selector + Add/Remove Binding Controls */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-[11px] gap-1">
                <span className="text-[var(--grey)]">参数绑定 ({selectedNode.bindings.length})</span>
                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    onClick={() => setShowAddBindingPicker((v) => !v)}
                    className={`px-1.5 h-5 border text-[10px] cursor-pointer transition-colors ${
                      showAddBindingPicker
                        ? 'border-[var(--ink)] bg-[var(--ink)] text-white'
                        : 'border-[var(--line)] hover:border-[var(--ink)] bg-paper text-[var(--ink)]'
                    }`}
                  >
                    + 添加参数绑定
                  </button>
                  {selectedNode.bindings.length > 0 && (
                    <button
                      type="button"
                      onClick={() => onRemoveDeformerBinding(selectedNode.id, safeBindingIndex)}
                      className="px-1.5 h-5 border border-[var(--line)] hover:border-[var(--ink)] bg-paper text-[10px] text-[var(--grey)] hover:text-[var(--ink)] cursor-pointer transition-colors"
                      title="移除当前选中的参数绑定"
                    >
                      - 移除绑定
                    </button>
                  )}
                </div>
              </div>

              {showAddBindingPicker && (
                <div className="border border-[var(--ink)] bg-[var(--soft)] p-2 space-y-1.5">
                  <div className="text-[10px] font-medium text-[var(--ink)]">添加参数绑定轴</div>
                  <SwissSelect
                    value={addBindingParam1}
                    onChange={(val) => setAddBindingParam1(val as ParamId)}
                    ariaLabel="选择主轴参数"
                    className="w-full h-7 px-2 text-[11px]"
                    options={PARAM_DEFINITIONS.map((p) => ({
                      value: p.id,
                      label: `主轴：${p.labelZh} (${p.id})`,
                    }))}
                  />
                  <SwissSelect
                    value={addBindingParam2}
                    onChange={(val) => setAddBindingParam2(val as ParamId | '')}
                    ariaLabel="选择第二轴参数"
                    className="w-full h-7 px-2 text-[11px]"
                    options={[
                      { value: '', label: '第二轴：无（1D 单轴）' },
                      ...PARAM_DEFINITIONS.filter((p) => p.id !== addBindingParam1).map((p) => ({
                        value: p.id,
                        label: `2D 联动：${p.labelZh} (${p.id})`,
                      })),
                    ]}
                  />
                  <div className="grid grid-cols-2 gap-1">
                    <button
                      type="button"
                      onClick={() => {
                        const paramIds: ParamId[] = addBindingParam2
                          ? [addBindingParam1, addBindingParam2]
                          : [addBindingParam1];
                        onAddDeformerBinding(selectedNode.id, paramIds);
                        setShowAddBindingPicker(false);
                        setAddBindingParam2('');
                      }}
                      className="h-6 bg-[var(--ink)] text-white text-[11px] font-medium hover:opacity-85 cursor-pointer"
                    >
                      确认添加
                    </button>
                    <button
                      type="button"
                      onClick={() => setShowAddBindingPicker(false)}
                      className="h-6 border border-[var(--line)] hover:border-[var(--ink)] bg-paper text-[11px] text-[var(--grey)] hover:text-[var(--ink)] cursor-pointer"
                    >
                      取消
                    </button>
                  </div>
                </div>
              )}

              {selectedNode.bindings.length > 0 ? (
                <div className="flex flex-wrap gap-1">
                  {selectedNode.bindings.map((b, idx) => {
                    const active = idx === safeBindingIndex;
                    const label =
                      b.paramIds.length > 0
                        ? b.paramIds.map(getParamShortLabel).join(' × ')
                        : '常量形态';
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
                        title={b.paramIds.join(' × ') || b.id}
                      >
                        {label}
                      </button>
                    );
                  })}
                </div>
              ) : (
                <div className="text-[10px] text-[var(--muted)] border border-[var(--line)] px-2 py-1.5">
                  当前变形器尚无参数绑定，点击「+ 添加参数绑定」新建
                </div>
              )}
            </div>

            {/* 2D XY Parameter Control Pad + 4-Corner Auto-Synthesis */}
            {deformer2DMeta && (
              <KeyformXYPad
                paramX={deformer2DMeta.paramX}
                paramY={deformer2DMeta.paramY}
                labelX={getParamShortLabel(deformer2DMeta.paramX)}
                labelY={getParamShortLabel(deformer2DMeta.paramY)}
                keysX={deformer2DMeta.keysX}
                keysY={deformer2DMeta.keysY}
                valueX={params[deformer2DMeta.paramX] ?? 0}
                valueY={params[deformer2DMeta.paramY] ?? 0}
                canSynthesize4Corners={
                  deformer2DMeta.keysX.length >= 3 && deformer2DMeta.keysY.length >= 3
                }
                onChangeXY={(x, y) =>
                  onChangeParamXY?.(deformer2DMeta.paramX, x, deformer2DMeta.paramY, y)
                }
                onSynthesize4Corners={() =>
                  onSynthesize4Corners?.({
                    kind: 'deformer',
                    deformerId: selectedNode.id,
                    bindingIndex: safeBindingIndex,
                  })
                }
              />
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

            {/* RotationDeformer Keyform Sliders (with pointer-down undo gesture capture) */}
            {selectedNode.type === 'rotation' && activeRotKf && (
              <div className="space-y-2 pt-2 border-t border-[var(--line)]">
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
                        onDragStart={onBeginGestureUndo}
                        onDragEnd={onEndGestureUndo}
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
              <div className="space-y-2 pt-2 border-t border-[var(--line)]">
                <div className="border border-[var(--ink)] bg-[var(--soft)] px-2.5 py-1.5 text-[11px] text-[var(--ink)] leading-relaxed">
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
        ) : selectedMeshNode ? (
          <>
            {/* ArtMesh Metadata Card */}
            <div className="border border-[var(--line)] bg-[var(--soft)]/50 p-2.5 space-y-2">
              <div className="flex items-center justify-between gap-1.5">
                <div className="text-[12px] font-bold text-[var(--ink)] truncate">
                  ◇ {selectedPartMeta?.nameZh || selectedMeshNode.partId}
                </div>
                <span className="px-1.5 py-0.5 border border-[var(--ink)] text-[10px] text-[var(--ink)] shrink-0">
                  ArtMesh
                </span>
              </div>

              <div className="text-[10px] text-[var(--grey)] num space-y-1">
                <div className="flex items-center justify-between gap-2">
                  <span>partId</span>
                  <span className="text-[var(--ink)] font-medium truncate">{selectedMeshNode.partId}</span>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span>网格顶点数</span>
                  <span className="text-[var(--ink)]">
                    {meshVertDims.cols} × {meshVertDims.rows} ({meshVertDims.vertCount} 顶点)
                  </span>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span className="shrink-0">绘制层级 (z)</span>
                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      onClick={() => onMoveArtMeshDrawOrder(selectedMeshNode.partId, 'down')}
                      title="下移一层（更靠后）"
                      className="w-6 h-6 border border-[var(--line)] hover:border-[var(--ink)] bg-paper text-[10px] text-[var(--ink)] cursor-pointer"
                    >
                      ↓
                    </button>
                    <input
                      type="number"
                      value={selectedMeshNode.baseDrawOrder}
                      onChange={(e) => {
                        const v = Number(e.target.value);
                        if (Number.isFinite(v)) {
                          onSetArtMeshDrawOrder(selectedMeshNode.partId, v);
                        }
                      }}
                      className="w-14 h-6 px-1.5 bg-paper border border-[var(--line)] focus:border-[var(--ink)] focus:outline-none text-[10px] text-center text-[var(--ink)] num"
                    />
                    <button
                      type="button"
                      onClick={() => onMoveArtMeshDrawOrder(selectedMeshNode.partId, 'up')}
                      title="上移一层（更靠前）"
                      className="w-6 h-6 border border-[var(--line)] hover:border-[var(--ink)] bg-paper text-[10px] text-[var(--ink)] cursor-pointer"
                    >
                      ↑
                    </button>
                  </div>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span className="shrink-0">父变形器</span>
                  <div className="flex-1 max-w-[165px]">
                    <SwissSelect
                      value={selectedMeshNode.parentDeformerId ?? ''}
                      onChange={(val) =>
                        onReparentArtMesh(selectedMeshNode.partId, val || null)
                      }
                      ariaLabel="选择父变形器"
                      className="w-full h-6 px-1.5 text-[10px]"
                      options={[
                        { value: '', label: '无（根级）' },
                        ...tree.deformers.map((d) => ({
                          value: d.id,
                          label: `${d.type === 'rotation' ? '↻' : '⊞'} ${d.nameZh || d.name}`,
                        })),
                      ]}
                    />
                  </div>
                </div>
              </div>
            </div>

            {/* ArtMesh Vertex Sculpt Brush Section */}
            <div className="space-y-2.5 border border-[var(--line)] p-2.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-bold text-[var(--ink)]">顶点画笔雕刻</span>
                <button
                  type="button"
                  onClick={() => {
                    const nextEnabled = !brushConfig.enabled;
                    onBrushConfigChange({ enabled: nextEnabled });
                    if (nextEnabled && !showOverlay) onToggleOverlay();
                  }}
                  className={`px-2 h-6 border text-[10px] font-medium cursor-pointer transition-colors ${
                    brushConfig.enabled
                      ? 'border-[var(--ink)] bg-[var(--ink)] text-white'
                      : 'border-[var(--line)] bg-paper text-[var(--grey)] hover:border-[var(--ink)] hover:text-[var(--ink)]'
                  }`}
                >
                  画笔雕刻: {brushConfig.enabled ? '已开启' : '未开启'}
                </button>
              </div>

              {/* 3 Segmented Brush Mode Buttons */}
              <div className="grid grid-cols-3 border border-[var(--line)]">
                {(
                  [
                    { id: 'push', label: '推拉' },
                    { id: 'smooth', label: '平滑' },
                    { id: 'erase', label: '还原' },
                  ] as const
                ).map(({ id, label }, idx) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => onBrushConfigChange({ mode: id })}
                    className={`h-7 text-[11px] cursor-pointer transition-colors ${
                      idx > 0 ? 'border-l border-[var(--line)]' : ''
                    } ${
                      brushConfig.mode === id
                        ? 'bg-[var(--ink)] text-white font-medium'
                        : 'bg-paper text-[var(--grey)] hover:text-[var(--ink)] hover:bg-[var(--soft)]'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>

              {/* Brush Radius & Strength Sliders */}
              <div className="space-y-2">
                <div>
                  <div className="flex items-baseline justify-between text-[11px] mb-0.5">
                    <span className="text-[var(--ink)]">笔刷半径</span>
                    <span className="num text-[11px] text-[var(--grey)]">
                      {Math.round(brushConfig.radiusPx)} px
                    </span>
                  </div>
                  <SwissSlider
                    min={15}
                    max={160}
                    step={1}
                    value={brushConfig.radiusPx}
                    onChange={(val) => onBrushConfigChange({ radiusPx: val })}
                    onDoubleClick={() => onBrushConfigChange({ radiusPx: 55 })}
                  />
                </div>
                <div>
                  <div className="flex items-baseline justify-between text-[11px] mb-0.5">
                    <span className="text-[var(--ink)]">笔刷强度</span>
                    <span className="num text-[11px] text-[var(--grey)]">
                      {brushConfig.strength.toFixed(2)}
                    </span>
                  </div>
                  <SwissSlider
                    min={0.1}
                    max={1.0}
                    step={0.02}
                    value={brushConfig.strength}
                    onChange={(val) => onBrushConfigChange({ strength: val })}
                    onDoubleClick={() => onBrushConfigChange({ strength: 0.6 })}
                  />
                </div>
              </div>

              {/* Sculpt Binding Selector + "+ 绑定参数形态" */}
              <div className="pt-2 border-t border-[var(--line)] space-y-1.5">
                <div className="flex items-center justify-between text-[11px] gap-1">
                  <span className="text-[var(--grey)]">雕刻形态层</span>
                  <button
                    type="button"
                    onClick={() => setShowMeshBindingPicker((v) => !v)}
                    className={`px-1.5 h-5 border text-[10px] cursor-pointer transition-colors ${
                      showMeshBindingPicker
                        ? 'border-[var(--ink)] bg-[var(--ink)] text-white'
                        : 'border-[var(--line)] hover:border-[var(--ink)] bg-paper text-[var(--ink)]'
                    }`}
                  >
                    + 绑定参数形态
                  </button>
                </div>

                {showMeshBindingPicker && (
                  <div className="border border-[var(--ink)] bg-[var(--soft)] p-2 space-y-1.5">
                    <SwissSelect
                      value={meshBindingParam}
                      onChange={(val) => setMeshBindingParam(val as ParamId)}
                      ariaLabel="选择顶点雕刻绑定参数"
                      className="w-full h-7 px-2 text-[11px]"
                      options={PARAM_DEFINITIONS.map((p) => ({
                        value: p.id,
                        label: `${p.labelZh} (${p.id})`,
                      }))}
                    />
                    <div className="grid grid-cols-2 gap-1">
                      <button
                        type="button"
                        onClick={() => {
                          onEnsureMeshSculptBinding(selectedMeshNode.partId, [meshBindingParam]);
                          setShowMeshBindingPicker(false);
                        }}
                        className="h-6 bg-[var(--ink)] text-white text-[11px] font-medium hover:opacity-85 cursor-pointer"
                      >
                        创建 / 切换
                      </button>
                      <button
                        type="button"
                        onClick={() => setShowMeshBindingPicker(false)}
                        className="h-6 border border-[var(--line)] hover:border-[var(--ink)] bg-paper text-[11px] text-[var(--grey)] hover:text-[var(--ink)] cursor-pointer"
                      >
                        取消
                      </button>
                    </div>
                  </div>
                )}

                <div className="flex flex-wrap gap-1">
                  {!meshSculptBindings.some((e) => e.binding.paramIds.length === 0) && (
                    <button
                      type="button"
                      onClick={() => onEnsureMeshSculptBinding(selectedMeshNode.partId, [])}
                      className="px-2 py-1 border border-[var(--line)] hover:border-[var(--ink)] bg-paper text-[11px] text-[var(--grey)] hover:text-[var(--ink)] cursor-pointer transition-colors"
                    >
                      + 默认形态
                    </button>
                  )}
                  {meshSculptBindings.map(({ bindingIndex, binding }) => {
                    const active = activeMeshSculptEntry?.bindingIndex === bindingIndex;
                    const label =
                      binding.paramIds.length > 0
                        ? binding.paramIds.map(getParamShortLabel).join(' × ')
                        : '默认形态';
                    return (
                      <button
                        key={binding.id}
                        type="button"
                        onClick={() => onSelectMeshBinding(bindingIndex)}
                        className={`px-2 py-1 border text-[11px] cursor-pointer transition-colors ${
                          active
                            ? 'border-[var(--ink)] bg-[var(--ink)] text-white font-medium'
                            : 'border-[var(--line)] bg-paper text-[var(--grey)] hover:border-[var(--ink)] hover:text-[var(--ink)]'
                        }`}
                        title={binding.paramIds.join(' × ') || '静态基础顶点形态'}
                      >
                        {label}
                      </button>
                    );
                  })}
                </div>

                {/* 2D XY Pad for 2-Parameter ArtMesh Binding */}
                {mesh2DMeta && activeMeshBindingForXY && (
                  <div className="pt-1">
                    <KeyformXYPad
                      paramX={mesh2DMeta.paramX}
                      paramY={mesh2DMeta.paramY}
                      labelX={getParamShortLabel(mesh2DMeta.paramX)}
                      labelY={getParamShortLabel(mesh2DMeta.paramY)}
                      keysX={mesh2DMeta.keysX}
                      keysY={mesh2DMeta.keysY}
                      valueX={params[mesh2DMeta.paramX] ?? 0}
                      valueY={params[mesh2DMeta.paramY] ?? 0}
                      canSynthesize4Corners={
                        mesh2DMeta.keysX.length >= 3 && mesh2DMeta.keysY.length >= 3
                      }
                      onChangeXY={(x, y) =>
                        onChangeParamXY?.(mesh2DMeta.paramX, x, mesh2DMeta.paramY, y)
                      }
                      onSynthesize4Corners={() =>
                        onSynthesize4Corners?.({
                          kind: 'mesh',
                          partId: selectedMeshNode.partId,
                          bindingIndex: activeMeshBindingForXY.bindingIndex,
                        })
                      }
                    />
                  </div>
                )}

                {/* Mesh Keyform Tick Pills */}
                {activeMeshSculptEntry && meshKeyformEntries.length > 0 && (
                  <div className="space-y-1.5 pt-1">
                    <div className="flex items-baseline justify-between text-[10px]">
                      <span className="text-[var(--grey)]">
                        关键点 ({meshKeyformEntries.length})
                      </span>
                      <span className="num text-[var(--muted)]">
                        {exactMatchedMeshKfIdx !== null
                          ? `已锁定 #${exactMatchedMeshKfIdx}`
                          : '插值中（点击吸附）'}
                      </span>
                    </div>
                    <div className="flex flex-wrap gap-1">
                      {meshKeyformEntries.map((entry) => {
                        const isExact = exactMatchedMeshKfIdx === entry.flatIndex;
                        const isSelected = safeMeshKeyformIndex === entry.flatIndex;
                        return (
                          <button
                            key={entry.flatIndex}
                            type="button"
                            onClick={() =>
                              onSelectMeshKeyform(
                                activeMeshSculptEntry.bindingIndex,
                                entry.flatIndex,
                                entry.paramPatch
                              )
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
                  </div>
                )}

                {brushConfig.enabled && (
                  <div className="border border-[var(--ink)] bg-[var(--soft)] px-2 py-1.5 text-[10px] text-[var(--ink)] leading-relaxed">
                    画笔已就绪：直接在左侧画布按住左键涂抹雕刻顶点
                  </div>
                )}

                {activeMeshSculptEntry && (
                  <button
                    type="button"
                    onClick={() =>
                      onResetMeshKeyform(
                        selectedMeshNode.partId,
                        activeMeshSculptEntry.bindingIndex,
                        safeMeshKeyformIndex
                      )
                    }
                    className="w-full h-7 border border-[var(--line)] hover:border-[var(--ink)] bg-paper hover:bg-[var(--soft)] text-[11px] text-[var(--ink)] cursor-pointer transition-colors"
                  >
                    重置当前顶点形态
                  </button>
                )}
              </div>
            </div>
          </>
        ) : (
          <div className="py-6 text-center text-[11px] text-[var(--muted)]">
            点击上方树节点编辑变形器或 ArtMesh 顶点
          </div>
        )}

        {/* Glue Seam Binding Section */}
        <div className="border border-[var(--line)] bg-paper p-2.5 space-y-2">
          <div className="flex items-center justify-between gap-1.5">
            <div className="flex items-baseline gap-1.5 min-w-0">
              <span className="text-[11px] font-bold text-[var(--ink)] shrink-0">Glue 接缝缝合</span>
              <span className="num text-[10px] text-[var(--muted)] truncate">
                {glues.length}组 · {totalGluePairs}对
              </span>
            </div>
            <button
              type="button"
              onClick={() => onToggleGlobalGlue?.()}
              title="全局开关 Glue 接缝缝合（实时对比缝合前后效果）"
              className={`px-2 h-6 border text-[10px] font-medium cursor-pointer transition-colors shrink-0 ${
                enableGlue
                  ? 'border-[#000000] bg-[#000000] text-white'
                  : 'border-[var(--line)] bg-paper text-[var(--grey)] hover:border-[var(--ink)] hover:text-[var(--ink)]'
              }`}
            >
              {enableGlue ? 'Glue 开' : 'Glue 关'}
            </button>
          </div>

          {glues.length > 0 ? (
            <div className="space-y-1.5">
              {glues.map((glue) => {
                const isGlueEnabled = glue.enabled !== false;
                return (
                  <div
                    key={glue.id}
                    className={`border p-2 space-y-1 transition-colors ${
                      isGlueEnabled && enableGlue
                        ? 'border-[var(--line)] bg-[var(--soft)]/40'
                        : 'border-[var(--line)]/70 bg-[var(--soft)]/20 opacity-70'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-1.5">
                      <div className="min-w-0 flex-1">
                        <div className="text-[11px] font-medium text-[var(--ink)] truncate">
                          {glue.nameZh || glue.name}
                        </div>
                        <div className="num text-[9px] text-[var(--grey)] truncate">
                          {glue.partA} ↔ {glue.partB} ({glue.pairs.length}对)
                        </div>
                      </div>
                      <div className="flex items-center gap-1 shrink-0">
                        <button
                          type="button"
                          onClick={() => onToggleGlue?.(glue.id)}
                          aria-pressed={isGlueEnabled}
                          title={isGlueEnabled ? '禁用此 Glue 接缝' : '启用此 Glue 接缝'}
                          className={`px-1.5 h-5 border text-[9px] cursor-pointer transition-colors ${
                            isGlueEnabled
                              ? 'border-[#000000] bg-[#000000] text-white'
                              : 'border-[var(--line)] bg-paper text-[var(--grey)] hover:border-[var(--ink)] hover:text-[var(--ink)]'
                          }`}
                        >
                          {isGlueEnabled ? '启用' : '关闭'}
                        </button>
                        <button
                          type="button"
                          onClick={() => onRemoveGlue?.(glue.id)}
                          title="删除此 Glue 接缝"
                          aria-label={`删除 ${glue.nameZh || glue.name}`}
                          className="w-5 h-5 border border-[var(--line)] hover:border-[var(--ink)] bg-paper text-[11px] leading-none text-[var(--grey)] hover:text-[var(--ink)] flex items-center justify-center cursor-pointer transition-colors"
                        >
                          ×
                        </button>
                      </div>
                    </div>

                    <div className="flex items-center gap-2">
                      <span className="text-[10px] text-[var(--grey)] shrink-0">强度</span>
                      <div className="flex-1 min-w-0">
                        <SwissSlider
                          min={0}
                          max={1}
                          step={0.05}
                          value={glue.intensity}
                          disabled={!isGlueEnabled || !enableGlue}
                          onDragStart={onBeginGestureUndo}
                          onDragEnd={onEndGestureUndo}
                          onChange={(val) => onSetGlueIntensity?.(glue.id, val)}
                          onDoubleClick={() => onSetGlueIntensity?.(glue.id, 1)}
                        />
                      </div>
                      <span className="num text-[10px] text-[var(--ink)] w-7 text-right shrink-0">
                        {glue.intensity.toFixed(2)}
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
          ) : (
            <div className="text-[10px] text-[var(--muted)] py-1">
              暂无接缝绑定，选择相邻的两个部件添加自动缝合
            </div>
          )}

          {/* Compact Add Glue Row */}
          <div className="pt-1.5 border-t border-[var(--line)] space-y-1.5">
            <div className="grid grid-cols-2 gap-1">
              <SwissSelect
                value={gluePartA}
                onChange={(val) => {
                  setGluePartA(val);
                  setGlueFeedback('');
                }}
                ariaLabel="选择缝合部件 A"
                className="w-full h-7 px-1.5 text-[10px]"
                options={[
                  { value: '', label: '部件 A...' },
                  ...parts.map((p) => ({ value: p.id, label: p.nameZh || p.id })),
                ]}
              />
              <SwissSelect
                value={gluePartB}
                onChange={(val) => {
                  setGluePartB(val);
                  setGlueFeedback('');
                }}
                ariaLabel="选择缝合部件 B"
                className="w-full h-7 px-1.5 text-[10px]"
                options={[
                  { value: '', label: '部件 B...' },
                  ...parts.map((p) => ({ value: p.id, label: p.nameZh || p.id })),
                ]}
              />
            </div>
            <button
              type="button"
              disabled={!gluePartA || !gluePartB || gluePartA === gluePartB}
              onClick={() => {
                if (!gluePartA || !gluePartB || gluePartA === gluePartB) return;
                const res = onAddGlue?.(gluePartA, gluePartB);
                if (res && res.message) {
                  setGlueFeedback(res.message);
                } else {
                  setGlueFeedback('');
                }
              }}
              className={`w-full h-7 border text-[11px] transition-colors ${
                gluePartA && gluePartB && gluePartA !== gluePartB
                  ? 'border-[var(--ink)] bg-paper text-[var(--ink)] hover:bg-[var(--ink)] hover:text-white cursor-pointer'
                  : 'border-[var(--line)] bg-[var(--soft)] text-[var(--muted)] cursor-not-allowed'
              }`}
            >
              + 缝合
            </button>
            {glueFeedback && (
              <div className="px-2 py-1 border border-[var(--line)] bg-[var(--soft)] text-[10px] text-[var(--ink)] leading-snug">
                {glueFeedback}
              </div>
            )}
          </div>
        </div>

        {/* Footer Reset All Deformers */}
        <div className="pt-2 border-t border-[var(--line)]">
          <button
            type="button"
            onClick={onResetAllDeformers}
            className="w-full h-7 border border-[var(--line)] hover:border-[var(--ink)] bg-paper hover:bg-[var(--soft)] text-[11px] text-[var(--ink)] cursor-pointer transition-colors"
          >
            重置全部变形器
          </button>
        </div>
      </div>
    </div>
  );
}
