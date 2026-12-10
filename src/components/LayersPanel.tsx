import { useMemo, useState, type DragEvent } from 'react';
import type { DeformerTree } from '../types/deformerTree';
import type { Live2DPartMeta } from '../types/live2d';
import { getPartDrawOrderMap, sortPartsBackToFront } from '../utils/deformerOps';

interface LayersPanelProps {
  tree: DeformerTree | null;
  parts: Live2DPartMeta[];
  treeVersion: number;
  partStates: Record<string, { visible: boolean; opacity: number }>;
  soloPartId: string | null;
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
  onUndo: () => void;
  onRedo: () => void;
  onSaveToDisk: () => void;
  onPeekEnter: (part: Live2DPartMeta, x: number, y: number) => void;
  onPeekMove: (x: number, y: number) => void;
  onPeekLeave: () => void;
}

export function LayersPanel({
  tree,
  parts,
  treeVersion,
  partStates,
  soloPartId,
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
  onUndo,
  onRedo,
  onSaveToDisk,
  onPeekEnter,
  onPeekMove,
  onPeekLeave,
}: LayersPanelProps) {
  const [query, setQuery] = useState('');
  const [draggingId, setDraggingId] = useState<string | null>(null);
  const [dropTarget, setDropTarget] = useState<{ partId: string; place: 'above' | 'below' } | null>(null);
  const [editingOrderId, setEditingOrderId] = useState<string | null>(null);
  const [editingOrderValue, setEditingOrderValue] = useState('');

  // Live front-to-back visual list (highest baseDrawOrder at top, lowest at bottom)
  const { frontToBack, orderMap } = useMemo(() => {
    const oMap = getPartDrawOrderMap(tree, parts);
    const list = sortPartsBackToFront(tree, parts).reverse();
    return { frontToBack: list, orderMap: oMap };
  }, [tree, parts, treeVersion]);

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
      </div>

      {/* Scrollable Layer List */}
      <div className="flex-1 overflow-y-auto divide-y divide-[var(--line)]">
        {visibleLayers.map((p) => {
          const st = partStates[p.id] ?? { visible: true, opacity: 1 };
          const isSolo = soloPartId === p.id;
          const liveOrder = orderMap.get(p.id) ?? p.zIndex;
          const fullIdx = frontToBack.findIndex((item) => item.id === p.id);
          const isTopmost = fullIdx === 0;
          const isBottommost = fullIdx === frontToBack.length - 1;
          const isDragging = draggingId === p.id;
          const dropAbove = dropTarget?.partId === p.id && dropTarget.place === 'above';
          const dropBelow = dropTarget?.partId === p.id && dropTarget.place === 'below';
          const isEditingOrder = editingOrderId === p.id;

          return (
            <div
              key={p.id}
              draggable={canDrag && !isEditingOrder}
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
              } ${isDragging ? 'opacity-40' : ''}`}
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
                    <span className="truncate">{p.id}</span>
                  </div>
                </div>
              </div>

              <div className="flex items-center gap-0.5 shrink-0">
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
          );
        })}
      </div>
    </div>
  );
}
