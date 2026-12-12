import { useMemo, useState, type DragEvent } from 'react';
import type { ArtMeshNode, DeformerTree, PartColorTint } from '../types/deformerTree';
import type { Live2DPartMeta, PartTintScope } from '../types/live2d';
import type { EffectiveDrawOrderInfo } from '../engine/webglRenderer';
import { getPartDrawOrderMap, sortPartsBackToFront } from '../utils/deformerOps';
import { SwissSlider } from './SwissSlider';

const TINT_SCOPES: { id: PartTintScope; label: string }[] = [
  { id: 'all', label: '全部' },
  { id: 'hair', label: '头发' },
  { id: 'body', label: '身体' },
  { id: 'head', label: '头部' },
  { id: 'face', label: '五官' },
  { id: 'accessory', label: '配饰' },
];

const MULTIPLY_PRESETS: { label: string; hex: string }[] = [
  { label: '白/原色', hex: '#ffffff' },
  { label: '柔粉', hex: '#ffd6e7' },
  { label: '冰蓝', hex: '#cde6ff' },
  { label: '暗夜', hex: '#8e98c8' },
  { label: '暖金', hex: '#ffe4b5' },
];

const SCREEN_PRESETS: { label: string; hex: string }[] = [
  { label: '黑/无', hex: '#000000' },
  { label: '暖光', hex: '#4a3620' },
  { label: '樱粉', hex: '#4a1f36' },
  { label: '天青', hex: '#1d3d4a' },
];

function hexToRgb01(hex: string): [number, number, number] {
  const clean = hex.replace('#', '').trim();
  if (clean.length !== 6) return [1, 1, 1];
  const r = parseInt(clean.slice(0, 2), 16);
  const g = parseInt(clean.slice(2, 4), 16);
  const b = parseInt(clean.slice(4, 6), 16);
  if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) return [1, 1, 1];
  return [r / 255, g / 255, b / 255];
}

function rgb01ToHex(r: number, g: number, b: number): string {
  const toByte = (v: number) =>
    Math.max(0, Math.min(255, Math.round((Number.isFinite(v) ? v : 0) * 255)))
      .toString(16)
      .padStart(2, '0');
  return `#${toByte(r)}${toByte(g)}${toByte(b)}`;
}

function isTintActive(tint: PartColorTint | undefined): boolean {
  if (!tint) return false;
  const mc = tint.multiplyColor;
  if (mc && mc[3] > 0.005 && (mc[0] < 0.995 || mc[1] < 0.995 || mc[2] < 0.995)) {
    return true;
  }
  const sc = tint.screenColor;
  if (sc && sc[3] > 0.005 && (sc[0] > 0.005 || sc[1] > 0.005 || sc[2] > 0.005)) {
    return true;
  }
  return false;
}

interface ColorTintControlsProps {
  tint: PartColorTint | undefined;
  onChange: (next: PartColorTint) => void;
  onDragStart?: () => void;
  onDragEnd?: () => void;
  compact?: boolean;
}

function ColorTintControls({
  tint,
  onChange,
  onDragStart,
  onDragEnd,
  compact = false,
}: ColorTintControlsProps) {
  const mc = tint?.multiplyColor;
  const sc = tint?.screenColor;
  const mulHex = mc ? rgb01ToHex(mc[0], mc[1], mc[2]) : '#ffffff';
  const mulStrength = mc ? mc[3] : 0;
  const scrHex = sc ? rgb01ToHex(sc[0], sc[1], sc[2]) : '#000000';
  const scrStrength = sc ? sc[3] : 0;

  const updateMultiplyHex = (hex: string) => {
    const normalized = hex.toLowerCase();
    if (normalized === '#ffffff') {
      onChange({ multiplyColor: undefined, screenColor: sc });
      return;
    }
    const [r, g, b] = hexToRgb01(normalized);
    const nextStrength = mulStrength >= 0.05 ? mulStrength : 1;
    onChange({ multiplyColor: [r, g, b, nextStrength], screenColor: sc });
  };

  const updateMultiplyStrength = (strength: number) => {
    const [r, g, b] = mc ? [mc[0], mc[1], mc[2]] : hexToRgb01(mulHex);
    onChange({ multiplyColor: [r, g, b, strength], screenColor: sc });
  };

  const updateScreenHex = (hex: string) => {
    const normalized = hex.toLowerCase();
    if (normalized === '#000000') {
      onChange({ multiplyColor: mc, screenColor: undefined });
      return;
    }
    const [r, g, b] = hexToRgb01(normalized);
    const nextStrength = scrStrength >= 0.05 ? scrStrength : 1;
    onChange({ multiplyColor: mc, screenColor: [r, g, b, nextStrength] });
  };

  const updateScreenStrength = (strength: number) => {
    const [r, g, b] = sc ? [sc[0], sc[1], sc[2]] : hexToRgb01(scrHex);
    onChange({ multiplyColor: mc, screenColor: [r, g, b, strength] });
  };

  return (
    <div className={compact ? 'space-y-2' : 'space-y-2.5'}>
      {/* Multiply Row */}
      <div className="space-y-1">
        <div className="flex items-center justify-between gap-1 text-[10px]">
          <span className="text-[var(--ink)] font-medium">乘算色 (Multiply)</span>
          <span className="num text-[var(--grey)]">
            {mulHex.toUpperCase()} · {Math.round(mulStrength * 100)}%
          </span>
        </div>
        <div className="flex items-center gap-1.5">
          <input
            type="color"
            value={mulHex}
            aria-label="乘算色取色器"
            onChange={(e) => updateMultiplyHex(e.target.value)}
            className="w-6 h-6 p-0 border border-[var(--ink)] bg-paper cursor-pointer shrink-0 rounded-none"
          />
          <div className="flex items-center gap-1 flex-wrap">
            {MULTIPLY_PRESETS.map((preset) => {
              const selected = mulHex.toLowerCase() === preset.hex;
              return (
                <button
                  key={preset.hex}
                  type="button"
                  title={`${preset.label} (${preset.hex})`}
                  onClick={() => updateMultiplyHex(preset.hex)}
                  style={{ backgroundColor: preset.hex }}
                  className={`w-4 h-4 border cursor-pointer transition-transform hover:scale-110 ${
                    selected
                      ? 'border-[#000000] outline-1 outline-[#000000]'
                      : 'border-[var(--line-strong)]'
                  }`}
                />
              );
            })}
          </div>
          <div className="flex-1 min-w-[68px]">
            <SwissSlider
              min={0}
              max={1}
              step={0.02}
              value={mulStrength}
              onDragStart={onDragStart}
              onDragEnd={onDragEnd}
              onChange={updateMultiplyStrength}
              onDoubleClick={() => updateMultiplyStrength(0)}
            />
          </div>
        </div>
      </div>

      {/* Screen Row */}
      <div className="space-y-1">
        <div className="flex items-center justify-between gap-1 text-[10px]">
          <span className="text-[var(--ink)] font-medium">滤色 (Screen)</span>
          <span className="num text-[var(--grey)]">
            {scrHex.toUpperCase()} · {Math.round(scrStrength * 100)}%
          </span>
        </div>
        <div className="flex items-center gap-1.5">
          <input
            type="color"
            value={scrHex}
            aria-label="滤色取色器"
            onChange={(e) => updateScreenHex(e.target.value)}
            className="w-6 h-6 p-0 border border-[var(--ink)] bg-paper cursor-pointer shrink-0 rounded-none"
          />
          <div className="flex items-center gap-1 flex-wrap">
            {SCREEN_PRESETS.map((preset) => {
              const selected = scrHex.toLowerCase() === preset.hex;
              return (
                <button
                  key={preset.hex}
                  type="button"
                  title={`${preset.label} (${preset.hex})`}
                  onClick={() => updateScreenHex(preset.hex)}
                  style={{ backgroundColor: preset.hex }}
                  className={`w-4 h-4 border cursor-pointer transition-transform hover:scale-110 ${
                    selected
                      ? 'border-[#000000] outline-1 outline-[#000000]'
                      : 'border-[var(--line-strong)]'
                  }`}
                />
              );
            })}
          </div>
          <div className="flex-1 min-w-[68px]">
            <SwissSlider
              min={0}
              max={1}
              step={0.02}
              value={scrStrength}
              onDragStart={onDragStart}
              onDragEnd={onDragEnd}
              onChange={updateScreenStrength}
              onDoubleClick={() => updateScreenStrength(0)}
            />
          </div>
        </div>
      </div>
    </div>
  );
}

interface LayersPanelProps {
  tree: DeformerTree | null;
  deformerTree?: DeformerTree | null;
  parts: Live2DPartMeta[];
  treeVersion: number;
  partStates: Record<string, { visible: boolean; opacity: number }>;
  soloPartId: string | null;
  effectiveDrawOrders?: Record<string, EffectiveDrawOrderInfo>;
  groupTints?: Partial<Record<PartTintScope, PartColorTint>>;
  canUndo: boolean;
  canRedo: boolean;
  isDirty: boolean;
  saveStatus: 'idle' | 'saving' | 'saved' | 'error';
  saveMessage: string;
  onToggleSolo: (partId: string) => void;
  onToggleVisible: (partId: string) => void;
  onShowAll: () => void;
  onExitSolo: () => void;
  onMoveLayer: (partId: string, direction: 'up' | 'down' | 'top' | 'bottom') => void;
  onReorderLayer: (sourcePartId: string, targetPartId: string, place: 'above' | 'below') => void;
  onSetLayerOrder: (partId: string, newOrder: number) => void;
  onResetLayerOrders: () => void;
  onChangeGroupTint?: (scope: PartTintScope, tint: PartColorTint) => void;
  onResetGroupTints?: () => void;
  onChangePartColorTint?: (partId: string, tint: PartColorTint) => void;
  onResetAllPartColorTints?: () => void;
  onBeginGestureUndo?: () => void;
  onEndGestureUndo?: () => void;
  onUndo: () => void;
  onRedo: () => void;
  onSaveToDisk: () => void;
  onPeekEnter: (part: Live2DPartMeta, x: number, y: number) => void;
  onPeekMove: (x: number, y: number) => void;
  onPeekLeave: () => void;
}

export function LayersPanel({
  tree,
  deformerTree,
  parts,
  treeVersion,
  partStates,
  soloPartId,
  effectiveDrawOrders,
  groupTints,
  canUndo,
  canRedo,
  isDirty,
  saveStatus,
  saveMessage,
  onToggleSolo,
  onToggleVisible,
  onShowAll,
  onExitSolo,
  onMoveLayer,
  onReorderLayer,
  onSetLayerOrder,
  onResetLayerOrders,
  onChangeGroupTint,
  onResetGroupTints,
  onChangePartColorTint,
  onResetAllPartColorTints,
  onBeginGestureUndo,
  onEndGestureUndo,
  onUndo,
  onRedo,
  onSaveToDisk,
  onPeekEnter,
  onPeekMove,
  onPeekLeave,
}: LayersPanelProps) {
  const resolvedTree = deformerTree ?? tree;
  const [query, setQuery] = useState('');
  const [draggingId, setDraggingId] = useState<string | null>(null);
  const [dropTarget, setDropTarget] = useState<{ partId: string; place: 'above' | 'below' } | null>(null);
  const [editingOrderId, setEditingOrderId] = useState<string | null>(null);
  const [editingOrderValue, setEditingOrderValue] = useState('');
  const [tintExpanded, setTintExpanded] = useState(false);
  const [activeTintScope, setActiveTintScope] = useState<PartTintScope>('all');
  const [editingTintPartId, setEditingTintPartId] = useState<string | null>(null);

  // Live front-to-back visual list (highest baseDrawOrder at top, lowest at bottom)
  const { frontToBack, orderMap } = useMemo(() => {
    const oMap = getPartDrawOrderMap(resolvedTree, parts);
    const list = sortPartsBackToFront(resolvedTree, parts).reverse();
    return { frontToBack: list, orderMap: oMap };
  }, [resolvedTree, parts, treeVersion]);

  const artMeshMap = useMemo(() => {
    const map = new Map<string, ArtMeshNode>();
    if (resolvedTree) {
      for (const m of resolvedTree.artMeshes) {
        map.set(m.partId, m);
      }
    }
    return map;
  }, [resolvedTree, treeVersion]);

  const hasAnyActiveTint = useMemo(() => {
    if (groupTints) {
      for (const scope of TINT_SCOPES) {
        if (isTintActive(groupTints[scope.id])) return true;
      }
    }
    if (resolvedTree) {
      for (const m of resolvedTree.artMeshes) {
        if (isTintActive({ multiplyColor: m.multiplyColor, screenColor: m.screenColor })) {
          return true;
        }
      }
    }
    return false;
  }, [groupTints, resolvedTree, treeVersion]);

  const trimmedQuery = query.trim().toLowerCase();
  const visibleLayers = useMemo(() => {
    if (!trimmedQuery) return frontToBack;
    return frontToBack.filter(
      (p) => p.nameZh.toLowerCase().includes(trimmedQuery) || p.id.toLowerCase().includes(trimmedQuery)
    );
  }, [frontToBack, trimmedQuery]);

  const canDrag = !trimmedQuery;

  const commitInlineOrder = (partId: string) => {
    const parsed = Number(editingOrderValue.trim());
    setEditingOrderId(null);
    if (Number.isFinite(parsed)) {
      onSetLayerOrder(partId, parsed);
    }
  };

  const handleDragStart = (e: DragEvent<HTMLDivElement>, partId: string) => {
    if (!canDrag) {
      e.preventDefault();
      return;
    }
    setDraggingId(partId);
    onPeekLeave();
    e.dataTransfer.effectAllowed = 'move';
    e.dataTransfer.setData('text/plain', partId);
  };

  const handleDragOver = (e: DragEvent<HTMLDivElement>, targetPartId: string) => {
    if (!canDrag || !draggingId || draggingId === targetPartId) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = 'move';
    const rect = e.currentTarget.getBoundingClientRect();
    const place: 'above' | 'below' = e.clientY - rect.top < rect.height * 0.5 ? 'above' : 'below';
    setDropTarget((prev) =>
      prev && prev.partId === targetPartId && prev.place === place ? prev : { partId: targetPartId, place }
    );
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>, targetPartId: string) => {
    e.preventDefault();
    const src = draggingId || e.dataTransfer.getData('text/plain');
    const place = dropTarget?.partId === targetPartId ? dropTarget.place : 'above';
    setDraggingId(null);
    setDropTarget(null);
    if (src && src !== targetPartId) {
      onReorderLayer(src, targetPartId, place);
    }
  };

  const handleDragEnd = () => {
    setDraggingId(null);
    setDropTarget(null);
  };

  return (
    <div
      className="flex-1 flex flex-col min-h-0"
      onMouseMove={(e) => {
        if (!draggingId) onPeekMove(e.clientX, e.clientY);
      }}
    >
      {/* Top Toolbar: Undo/Redo, Reset Order, Save to Disk */}
      <div className="p-3 border-b border-[var(--line)] space-y-2 shrink-0">
        <div className="grid grid-cols-4 gap-1">
          <button
            type="button"
            disabled={!canUndo}
            onClick={onUndo}
            title="撤销 (Cmd/Ctrl+Z)"
            className={`h-7 border text-[10px] transition-colors ${
              canUndo
                ? 'border-[var(--line)] hover:border-[var(--ink)] bg-paper text-[var(--ink)] cursor-pointer'
                : 'border-[var(--line)] bg-[var(--soft)] text-[var(--muted)] cursor-not-allowed'
            }`}
          >
            ↶ 撤销
          </button>
          <button
            type="button"
            disabled={!canRedo}
            onClick={onRedo}
            title="重做 (Cmd/Ctrl+Shift+Z)"
            className={`h-7 border text-[10px] transition-colors ${
              canRedo
                ? 'border-[var(--line)] hover:border-[var(--ink)] bg-paper text-[var(--ink)] cursor-pointer'
                : 'border-[var(--line)] bg-[var(--soft)] text-[var(--muted)] cursor-not-allowed'
            }`}
          >
            ↷ 重做
          </button>
          <button
            type="button"
            onClick={onResetLayerOrders}
            title="恢复模型默认遮挡层级"
            className="h-7 border border-[var(--line)] hover:border-[var(--ink)] bg-paper text-[10px] text-[var(--ink)] cursor-pointer transition-colors"
          >
            重置层级
          </button>
          <button
            type="button"
            disabled={saveStatus === 'saving'}
            onClick={onSaveToDisk}
            title="将当前层级与变形器写回 rig.json"
            className={`h-7 border text-[10px] font-medium transition-colors flex items-center justify-center gap-1 ${
              saveStatus === 'saving'
                ? 'border-[var(--line)] bg-[var(--soft)] text-[var(--muted)] cursor-wait'
                : 'border-[var(--ink)] bg-[var(--ink)] text-white hover:opacity-90 cursor-pointer'
            }`}
          >
            {isDirty && saveStatus !== 'saving' && (
              <span className="inline-block w-1.5 h-1.5 bg-white" aria-label="有未保存的修改" />
            )}
            <span>{saveStatus === 'saving' ? '保存中' : '保存'}</span>
          </button>
        </div>

        {saveMessage && (
          <div
            className={`px-2 py-1 border text-[10px] leading-snug ${
              saveStatus === 'error'
                ? 'border-[var(--ink)] bg-[var(--soft)] text-[var(--ink)]'
                : 'border-[var(--line)] bg-[var(--soft)] text-[var(--grey)]'
            }`}
          >
            {saveMessage}
          </div>
        )}

        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="搜索图层名或 ID..."
          className="w-full h-8 px-2.5 bg-[var(--soft)] border border-[var(--line)] focus:border-[var(--ink)] focus:bg-paper focus:outline-none text-[12px]"
        />

        <div className="flex items-center justify-between text-[10px] text-[var(--grey)]">
          <span className="num">
            {canDrag ? '拖拽或 ↑↓ 调层 · 顶层在前' : `筛选 ${visibleLayers.length} / ${parts.length} 个部件`}
          </span>
          <div className="flex items-center gap-2.5">
            {soloPartId && (
              <button
                type="button"
                onClick={onExitSolo}
                className="text-[var(--ink)] font-bold underline cursor-pointer"
              >
                退出独显
              </button>
            )}
            <button
              type="button"
              onClick={onShowAll}
              className="hover:text-[var(--ink)] underline cursor-pointer"
            >
              全部显示
            </button>
          </div>
        </div>
        {/* Multiply / Screen Color Tint Section (Collapsible) */}
        <div className="border border-[var(--line)] bg-[var(--soft)]/35">
          <div className="flex items-center justify-between gap-1.5 px-2 py-1.5">
            <button
              type="button"
              onClick={() => setTintExpanded((v) => !v)}
              className="flex items-center gap-1.5 text-[11px] font-medium text-[var(--ink)] cursor-pointer min-w-0"
            >
              <span className="text-[10px] text-[var(--grey)]">{tintExpanded ? '▾' : '▸'}</span>
              <span>乘算色 / 滤色</span>
              {hasAnyActiveTint && (
                <span className="inline-block w-1.5 h-1.5 bg-[#000000] shrink-0" title="已启用着色" />
              )}
            </button>
            <div className="flex items-center gap-1 shrink-0">
              <button
                type="button"
                onClick={() => {
                  onResetGroupTints?.();
                  onResetAllPartColorTints?.();
                }}
                className="px-1.5 h-5 border border-[var(--line)] hover:border-[var(--ink)] bg-paper text-[10px] text-[var(--grey)] hover:text-[var(--ink)] cursor-pointer transition-colors"
                title="重置全部组级与单部件乘算色/滤色"
              >
                重置着色
              </button>
            </div>
          </div>

          {tintExpanded && (
            <div className="px-2 pb-2 pt-1.5 border-t border-[var(--line)] bg-paper space-y-2">
              <div className="grid grid-cols-6 border border-[var(--line)]">
                {TINT_SCOPES.map((s, idx) => {
                  const active = activeTintScope === s.id;
                  const scopeHasTint = isTintActive(groupTints?.[s.id]);
                  return (
                    <button
                      key={s.id}
                      type="button"
                      onClick={() => setActiveTintScope(s.id)}
                      className={`h-6 text-[10px] cursor-pointer transition-colors relative ${
                        idx > 0 ? 'border-l border-[var(--line)]' : ''
                      } ${
                        active
                          ? 'bg-[#000000] text-white font-medium'
                          : 'bg-paper text-[var(--grey)] hover:text-[var(--ink)] hover:bg-[var(--soft)]'
                      }`}
                    >
                      {s.label}
                      {scopeHasTint && !active && (
                        <span className="absolute top-0.5 right-0.5 w-1 h-1 bg-[#000000]" />
                      )}
                    </button>
                  );
                })}
              </div>

              <ColorTintControls
                tint={groupTints?.[activeTintScope]}
                onChange={(nextTint) => onChangeGroupTint?.(activeTintScope, nextTint)}
              />
            </div>
          )}
        </div>
      </div>

      {/* Scrollable Layer List */}
      <div className="flex-1 overflow-y-auto divide-y divide-[var(--line)]">
        {visibleLayers.map((p) => {
          const st = partStates[p.id] ?? { visible: true, opacity: 1 };
          const isSolo = soloPartId === p.id;
          const liveOrder = orderMap.get(p.id) ?? p.zIndex;
          const drawInfo = effectiveDrawOrders?.[p.id];
          const isDrawShifted = Boolean(drawInfo && Math.abs(drawInfo.offset) >= 0.5);
          const roundedOffset = drawInfo ? Math.round(drawInfo.offset) : 0;
          const meshNode = artMeshMap.get(p.id);
          const partTint: PartColorTint | undefined =
            meshNode && (meshNode.multiplyColor || meshNode.screenColor)
              ? { multiplyColor: meshNode.multiplyColor, screenColor: meshNode.screenColor }
              : undefined;
          const partHasTint = isTintActive(partTint);
          const isEditingTint = editingTintPartId === p.id;
          const fullIdx = frontToBack.findIndex((item) => item.id === p.id);
          const isTopmost = fullIdx === 0;
          const isBottommost = fullIdx === frontToBack.length - 1;
          const isDragging = draggingId === p.id;
          const dropAbove = dropTarget?.partId === p.id && dropTarget.place === 'above';
          const dropBelow = dropTarget?.partId === p.id && dropTarget.place === 'below';
          const isEditingOrder = editingOrderId === p.id;

          const swatchBg =
            partTint?.multiplyColor && partTint.multiplyColor[3] > 0.01
              ? rgb01ToHex(
                  partTint.multiplyColor[0],
                  partTint.multiplyColor[1],
                  partTint.multiplyColor[2]
                )
              : partTint?.screenColor && partTint.screenColor[3] > 0.01
                ? rgb01ToHex(
                    partTint.screenColor[0],
                    partTint.screenColor[1],
                    partTint.screenColor[2]
                  )
                : undefined;

          return (
            <div key={p.id} className="bg-paper">
              <div
                draggable={canDrag && !isEditingOrder && !isEditingTint}
                onDragStart={(e) => handleDragStart(e, p.id)}
                onDragOver={(e) => handleDragOver(e, p.id)}
                onDrop={(e) => handleDrop(e, p.id)}
                onDragEnd={handleDragEnd}
                onMouseEnter={(e) => {
                  if (!draggingId) onPeekEnter(p, e.clientX, e.clientY);
                }}
                onMouseLeave={onPeekLeave}
                className={`relative flex items-center justify-between gap-1.5 px-2.5 py-2 hover:bg-[var(--soft)] transition-colors ${
                  isSolo ? 'bg-[var(--soft)]' : ''
                } ${isDrawShifted ? 'border-l-2 border-l-[#000000] bg-[var(--soft)]/60' : ''} ${
                  isDragging ? 'opacity-40' : ''
                }`}
              >
                {/* Crisp drop slot indicator line */}
                {dropAbove && (
                  <div className="pointer-events-none absolute inset-x-0 top-0 h-[2px] bg-[var(--ink)] z-10" />
                )}
                {dropBelow && (
                  <div className="pointer-events-none absolute inset-x-0 bottom-0 h-[2px] bg-[var(--ink)] z-10" />
                )}

                <div className="flex items-center gap-2 min-w-0 flex-1">
                  <span
                    title={canDrag ? '按住拖拽调整上下层级' : '清空搜索框后支持拖拽排序'}
                    className={`text-[11px] leading-none shrink-0 select-none ${
                      canDrag ? 'text-[var(--muted)] hover:text-[var(--ink)] cursor-grab active:cursor-grabbing' : 'text-[var(--line)]'
                    }`}
                  >
                    ⋮⋮
                  </span>
                  <div className="w-7 h-7 shrink-0 bg-checker-light border border-[var(--line)] flex items-center justify-center p-0.5">
                    <img src={p.src} alt="" loading="lazy" className="max-w-full max-h-full object-contain pointer-events-none" />
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className={`text-[11px] truncate ${st.visible ? 'text-[var(--ink)]' : 'text-[var(--muted)] line-through'}`}>
                      {p.nameZh}
                    </div>
                    <div className="flex items-center gap-1 text-[10px] text-[var(--grey)] num">
                      {isEditingOrder ? (
                        <input
                          type="number"
                          autoFocus
                          value={editingOrderValue}
                          onChange={(e) => setEditingOrderValue(e.target.value)}
                          onBlur={() => commitInlineOrder(p.id)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter') commitInlineOrder(p.id);
                            else if (e.key === 'Escape') setEditingOrderId(null);
                          }}
                          onClick={(e) => e.stopPropagation()}
                          className="w-12 h-4 px-1 bg-paper border border-[var(--ink)] text-[10px] text-[var(--ink)] num focus:outline-none"
                        />
                      ) : (
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            setEditingOrderId(p.id);
                            setEditingOrderValue(String(liveOrder));
                          }}
                          title="点击直接输入精确层级数值（数值越大越靠前）"
                          className="px-1 bg-[var(--soft)] hover:bg-[var(--ink)] hover:text-white border border-[var(--line)] text-[9px] text-[var(--ink)] num cursor-pointer transition-colors"
                        >
                          z{String(liveOrder).padStart(2, '0')}
                        </button>
                      )}
                      {isDrawShifted && (
                        <span
                          className="px-1 bg-[#000000] text-white text-[9px] leading-tight num shrink-0"
                          title={`实时动态绘制层级偏移：基础 ${Math.round(drawInfo!.base)} → 当前 ${Math.round(drawInfo!.effective)}`}
                        >
                          Δ{roundedOffset > 0 ? `+${roundedOffset}` : roundedOffset}
                        </span>
                      )}
                      <span className="truncate">{p.id}</span>
                    </div>
                  </div>
                </div>

                <div className="flex items-center gap-0.5 shrink-0">
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      setEditingTintPartId((cur) => (cur === p.id ? null : p.id));
                    }}
                    title="单部件乘算色/滤色（保存至 rig.json）"
                    aria-label={`编辑 ${p.nameZh} 乘算色与滤色`}
                    className={`w-5 h-6 border flex items-center justify-center cursor-pointer transition-colors ${
                      isEditingTint
                        ? 'border-[#000000] bg-[#000000]'
                        : partHasTint
                          ? 'border-[#000000] bg-paper'
                          : 'border-[var(--line)] hover:border-[var(--ink)] bg-paper'
                    }`}
                  >
                    <span
                      style={swatchBg ? { backgroundColor: swatchBg } : undefined}
                      className={`w-2.5 h-2.5 border ${
                        isEditingTint
                          ? 'border-white'
                          : partHasTint
                            ? 'border-[#000000]'
                            : 'border-[var(--grey)] bg-paper'
                      }`}
                    />
                  </button>
                  <button
                    type="button"
                    disabled={isTopmost}
                    onClick={() => onMoveLayer(p.id, 'up')}
                    title="上移一层（更靠前）"
                    aria-label={`上移一层 ${p.nameZh}`}
                    className={`w-5 h-6 border text-[10px] flex items-center justify-center transition-colors ${
                      isTopmost
                        ? 'border-[var(--line)] text-[var(--line)] cursor-not-allowed'
                        : 'border-[var(--line)] text-[var(--grey)] hover:border-[var(--ink)] hover:text-[var(--ink)] bg-paper cursor-pointer'
                    }`}
                  >
                    ↑
                  </button>
                  <button
                    type="button"
                    disabled={isBottommost}
                    onClick={() => onMoveLayer(p.id, 'down')}
                    title="下移一层（更靠后）"
                    aria-label={`下移一层 ${p.nameZh}`}
                    className={`w-5 h-6 border text-[10px] flex items-center justify-center transition-colors ${
                      isBottommost
                        ? 'border-[var(--line)] text-[var(--line)] cursor-not-allowed'
                        : 'border-[var(--line)] text-[var(--grey)] hover:border-[var(--ink)] hover:text-[var(--ink)] bg-paper cursor-pointer'
                    }`}
                  >
                    ↓
                  </button>
                  <button
                    type="button"
                    onClick={() => onToggleSolo(p.id)}
                    className={`px-1.5 h-6 border text-[10px] cursor-pointer transition-colors ${
                      isSolo
                        ? 'border-[var(--ink)] bg-[var(--ink)] text-white'
                        : 'border-[var(--line)] text-[var(--grey)] hover:border-[var(--ink)] hover:text-[var(--ink)]'
                    }`}
                    title="单独高亮查看该部件"
                  >
                    独
                  </button>
                  <button
                    type="button"
                    onClick={() => onToggleVisible(p.id)}
                    className={`px-1.5 h-6 border text-[10px] cursor-pointer transition-colors ${
                      st.visible
                        ? 'border-[var(--line)] bg-paper text-[var(--ink)] hover:border-[var(--ink)]'
                        : 'border-[var(--line)] bg-[var(--soft)] text-[var(--muted)] hover:text-[var(--ink)]'
                    }`}
                    title={st.visible ? '隐藏该部件' : '显示该部件'}
                  >
                    {st.visible ? '显' : '隐'}
                  </button>
                </div>
              </div>

              {isEditingTint && (
                <div
                  className="px-2.5 py-2 border-t border-[var(--line)] bg-[var(--soft)]/55 space-y-2"
                  onMouseEnter={onPeekLeave}
                >
                  <div className="flex items-center justify-between text-[10px]">
                    <span className="font-medium text-[var(--ink)] truncate">
                      部件着色 · {p.nameZh}
                    </span>
                    <div className="flex items-center gap-1.5 shrink-0">
                      <button
                        type="button"
                        onClick={() => onChangePartColorTint?.(p.id, {})}
                        className="px-1.5 h-5 border border-[var(--line)] hover:border-[var(--ink)] bg-paper text-[10px] text-[var(--grey)] hover:text-[var(--ink)] cursor-pointer"
                      >
                        清除
                      </button>
                      <button
                        type="button"
                        onClick={() => setEditingTintPartId(null)}
                        className="px-1.5 h-5 border border-[var(--line)] hover:border-[var(--ink)] bg-paper text-[10px] text-[var(--ink)] cursor-pointer"
                      >
                        收起
                      </button>
                    </div>
                  </div>
                  <ColorTintControls
                    tint={partTint}
                    compact
                    onDragStart={onBeginGestureUndo}
                    onDragEnd={onEndGestureUndo}
                    onChange={(nextTint) => onChangePartColorTint?.(p.id, nextTint)}
                  />
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
