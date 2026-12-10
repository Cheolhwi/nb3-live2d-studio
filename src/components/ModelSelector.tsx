import { useEffect, useRef, useState } from 'react';

export interface SelectableModelEntry {
  id: string;
  name: string;
  rigUrl: string;
  partCount: number;
  zipUrl?: string;
  isBuiltIn?: boolean;
}

interface ModelSelectorProps {
  models: SelectableModelEntry[];
  activeRigUrl: string;
  onSelectModel: (model: SelectableModelEntry) => void;
  onDeleteModel: (model: SelectableModelEntry) => Promise<void>;
  onOpenDecompose: () => void;
}

function getThumbUrl(rigUrl: string): string {
  return rigUrl.replace(/rig\.json$/, 'master_front.png');
}

function isBuiltInModel(m: SelectableModelEntry): boolean {
  if (typeof m.isBuiltIn === 'boolean') return m.isBuiltIn;
  return m.id === 'default' || m.id === 'katana_girl';
}

export function ModelSelector({
  models,
  activeRigUrl,
  onSelectModel,
  onDeleteModel,
  onOpenDecompose,
}: ModelSelectorProps) {
  const [open, setOpen] = useState(false);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const rootRef = useRef<HTMLDivElement | null>(null);

  const activeModel = models.find((m) => m.rigUrl === activeRigUrl) ?? models[0];
  const activeThumb = getThumbUrl(activeRigUrl);

  useEffect(() => {
    if (!open) {
      setConfirmDeleteId(null);
      setDeleteError(null);
      return;
    }
    const handleOutside = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    window.addEventListener('mousedown', handleOutside);
    window.addEventListener('keydown', handleKey);
    return () => {
      window.removeEventListener('mousedown', handleOutside);
      window.removeEventListener('keydown', handleKey);
    };
  }, [open]);

  const handleConfirmDelete = async (model: SelectableModelEntry) => {
    setDeletingId(model.id);
    setDeleteError(null);
    try {
      await onDeleteModel(model);
      setConfirmDeleteId(null);
    } catch (err) {
      setDeleteError(err instanceof Error ? err.message : String(err));
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <div ref={rootRef} className="relative flex items-center gap-2 min-w-0">
      <button
        type="button"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-label="切换或管理角色模型"
        onClick={() => setOpen((v) => !v)}
        title={activeModel?.name}
        className={`flex items-center gap-2 w-[196px] lg:w-[250px] h-8 pl-1 pr-2 bg-[var(--soft)] border transition-colors cursor-pointer text-left focus:outline-none ${
          open ? 'border-[var(--ink)] bg-paper' : 'border-[var(--line)] hover:border-[var(--ink)]'
        }`}
      >
        <div className="w-6 h-6 shrink-0 bg-paper border border-[var(--line)] flex items-center justify-center overflow-hidden p-0.5">
          <img
            src={activeThumb}
            alt={activeModel?.name ?? 'model'}
            className="max-w-full max-h-full object-contain"
          />
        </div>
        <span className="flex-1 min-w-0 truncate text-[12px] text-[var(--ink)] font-medium">
          {activeModel?.name ?? '选择模型'}
        </span>
        {activeModel && (
          <span className="num text-[10px] text-[var(--grey)] shrink-0">
            {activeModel.partCount}
          </span>
        )}
        <span className="text-[10px] text-[var(--grey)] shrink-0 leading-none">
          {open ? '▴' : '▾'}
        </span>
      </button>

      {open && (
        <div
          role="listbox"
          aria-label="角色模型列表"
          className="absolute left-0 top-full mt-1.5 z-50 w-[330px] max-w-[calc(100vw-24px)] bg-paper border border-[var(--ink)] shadow-[6px_6px_0_0_rgba(0,0,0,0.08)]"
        >
          {/* Popover Header */}
          <div className="px-3 py-2 border-b border-[var(--line)] bg-[var(--soft)] flex items-center justify-between gap-2">
            <span className="text-[11px] font-bold text-[var(--ink)] tracking-[0.02em]">
              角色模型库 <span className="num font-normal text-[var(--grey)]">· {models.length}</span>
            </span>
            <button
              type="button"
              onClick={() => {
                setOpen(false);
                onOpenDecompose();
              }}
              className="text-[10px] text-[var(--ink)] hover:underline cursor-pointer"
            >
              + 上传拆件
            </button>
          </div>

          {deleteError && (
            <div className="px-3 py-2 border-b border-[var(--line)] bg-[var(--soft)] text-[11px] text-[var(--ink)] leading-snug">
              删除失败：{deleteError}
            </div>
          )}

          {/* Model Rows */}
          <div className="max-h-[340px] overflow-y-auto divide-y divide-[var(--line)]">
            {models.map((m) => {
              const active = m.rigUrl === activeRigUrl;
              const builtIn = isBuiltInModel(m);
              const confirming = confirmDeleteId === m.id;
              const deleting = deletingId === m.id;

              return (
                <div
                  key={m.rigUrl}
                  className={`px-2.5 py-2 transition-colors ${
                    active ? 'bg-[var(--soft)]' : 'bg-paper hover:bg-[var(--soft)]/60'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <button
                      type="button"
                      role="option"
                      aria-selected={active}
                      disabled={deleting}
                      onClick={() => {
                        onSelectModel(m);
                        setOpen(false);
                      }}
                      className="flex-1 min-w-0 flex items-center gap-2.5 text-left cursor-pointer focus:outline-none"
                    >
                      <div className="relative w-8 h-9 shrink-0 bg-checker-light border border-[var(--line)] flex items-center justify-center overflow-hidden p-0.5">
                        <img
                          src={getThumbUrl(m.rigUrl)}
                          alt=""
                          loading="lazy"
                          className="max-w-full max-h-full object-contain"
                        />
                        {active && (
                          <span className="absolute top-0 left-0 w-1.5 h-full bg-[var(--ink)]" />
                        )}
                      </div>
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-1.5 min-w-0">
                          <span
                            className={`text-[12px] truncate ${
                              active ? 'font-bold text-[var(--ink)]' : 'text-[var(--ink)]'
                            }`}
                            title={m.name}
                          >
                            {m.name}
                          </span>
                          {active && (
                            <span className="text-[10px] text-[var(--ink)] shrink-0">✓</span>
                          )}
                        </div>
                        <div className="flex items-center gap-1.5 mt-0.5 text-[10px] text-[var(--grey)] num">
                          <span>{m.partCount} 部件</span>
                          <span>·</span>
                          <span>{builtIn ? '内置示例' : '自动拆件'}</span>
                        </div>
                      </div>
                    </button>

                    {/* Action Area: Built-in tag or Delete trigger */}
                    <div className="shrink-0 flex items-center gap-1">
                      {builtIn ? (
                        <span className="px-1.5 py-0.5 border border-[var(--line)] text-[9px] text-[var(--muted)]">
                          示例
                        </span>
                      ) : !confirming ? (
                        <button
                          type="button"
                          disabled={Boolean(deletingId)}
                          onClick={(e) => {
                            e.stopPropagation();
                            setDeleteError(null);
                            setConfirmDeleteId(m.id);
                          }}
                          title={`删除自动拆件模型 ${m.name}`}
                          className="px-2 h-6 border border-[var(--line)] hover:border-[var(--ink)] bg-paper hover:bg-[var(--ink)] hover:text-white text-[10px] text-[var(--grey)] cursor-pointer transition-colors"
                        >
                          删除
                        </button>
                      ) : null}
                    </div>
                  </div>

                  {/* Inline Two-Step Swiss Delete Confirmation (zero OS confirm dialog) */}
                  {confirming && !builtIn && (
                    <div className="mt-2 pt-2 border-t border-[var(--line)] flex items-center justify-between gap-2">
                      <span className="text-[10px] text-[var(--ink)]">
                        确认永久删除该拆件模型与本地文件？
                      </span>
                      <div className="flex items-center gap-1 shrink-0">
                        <button
                          type="button"
                          disabled={deleting}
                          onClick={(e) => {
                            e.stopPropagation();
                            setConfirmDeleteId(null);
                          }}
                          className="px-2 h-6 border border-[var(--line)] hover:border-[var(--ink)] bg-paper text-[10px] text-[var(--grey)] cursor-pointer"
                        >
                          取消
                        </button>
                        <button
                          type="button"
                          disabled={deleting}
                          onClick={(e) => {
                            e.stopPropagation();
                            handleConfirmDelete(m);
                          }}
                          className="px-2.5 h-6 border border-[var(--ink)] bg-[var(--ink)] text-white text-[10px] font-medium hover:opacity-90 cursor-pointer"
                        >
                          {deleting ? '删除中...' : '确认删除'}
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
