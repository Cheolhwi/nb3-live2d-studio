import { useEffect, useRef, useState } from 'react';
import type { Moc3TargetVersion } from '../export/moc3Writer';

export interface ExportMenuProps {
  disabled?: boolean;
  exportingLabel?: string | null;
  lastToast?: { kind: 'ok' | 'err'; text: string } | null;
  legacyZipUrl?: string;
  onExportCubismZip: (version: Moc3TargetVersion) => void;
  onExportPsd: () => void;
  onExportRigJson: () => void;
}

export function ExportMenu({
  disabled = false,
  exportingLabel = null,
  lastToast = null,
  legacyZipUrl,
  onExportCubismZip,
  onExportPsd,
  onExportRigJson,
}: ExportMenuProps) {
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    window.addEventListener('mousedown', onPointerDown);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('mousedown', onPointerDown);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [open]);

  const busy = Boolean(exportingLabel);

  return (
    <div ref={rootRef} className="relative shrink-0">
      <button
        type="button"
        disabled={disabled || busy}
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        aria-haspopup="menu"
        className={`h-8 px-2.5 border text-[11px] font-medium flex items-center gap-1.5 whitespace-nowrap transition-colors ${
          disabled || busy
            ? 'border-[var(--line)] bg-[var(--soft)] text-[var(--muted)] cursor-wait'
            : open
              ? 'border-[var(--ink)] bg-[var(--ink)] text-white cursor-pointer'
              : 'border-[var(--line)] bg-paper text-[var(--ink)] hover:border-[var(--ink)] cursor-pointer'
        }`}
      >
        <span>{busy ? exportingLabel : '导出模型'}</span>
        {!busy && <span className="text-[9px] opacity-70">{open ? '▴' : '▾'}</span>}
      </button>

      {open && !busy && (
        <div
          role="menu"
          className="absolute right-0 top-[calc(100%+6px)] z-50 w-[284px] border border-[var(--ink)] bg-paper shadow-[0_10px_30px_rgba(0,0,0,0.12)] divide-y divide-[var(--line)]"
        >
          <div className="px-3 py-2 bg-[var(--soft)] flex items-center justify-between">
            <span className="text-[10px] font-medium tracking-wide text-[var(--ink)]">
              导出 Live2D 模型与工程
            </span>
            <span className="text-[9px] num text-[var(--muted)]">VTS / EX / PSD</span>
          </div>

          <div className="p-1.5 space-y-1">
            <button
              type="button"
              role="menuitem"
              onClick={() => {
                setOpen(false);
                onExportCubismZip('4.0');
              }}
              className="w-full text-left px-2.5 py-2 border border-transparent hover:border-[var(--ink)] hover:bg-[var(--soft)] cursor-pointer transition-colors"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-medium text-[var(--ink)]">
                  Cubism 4.0 模型包 (.zip)
                </span>
                <span className="px-1.5 py-0.5 text-[9px] bg-[var(--ink)] text-white">
                  VTS / EX 推荐
                </span>
              </div>
              <div className="mt-0.5 text-[10px] text-[var(--grey)] leading-snug">
                含 .moc3（含透刘海/投影/腮红）、图集、13 组果冻眼/毛发物理、表情与动作，VTS 首次加载点自动设置即可
              </div>
            </button>

            <button
              type="button"
              role="menuitem"
              onClick={() => {
                setOpen(false);
                onExportCubismZip('4.2');
              }}
              className="w-full text-left px-2.5 py-2 border border-transparent hover:border-[var(--ink)] hover:bg-[var(--soft)] cursor-pointer transition-colors"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-medium text-[var(--ink)]">
                  Cubism 4.2 模型包 (.zip)
                </span>
                <span className="px-1.5 py-0.5 text-[9px] border border-[var(--line)] text-[var(--grey)]">
                  含正片叠底/滤色
                </span>
              </div>
              <div className="mt-0.5 text-[10px] text-[var(--grey)] leading-snug">
                保留图层着色信息，适合新版 VTube Studio / Cubism 4.2+
              </div>
            </button>

            <button
              type="button"
              role="menuitem"
              onClick={() => {
                setOpen(false);
                onExportPsd();
              }}
              className="w-full text-left px-2.5 py-2 border border-transparent hover:border-[var(--ink)] hover:bg-[var(--soft)] cursor-pointer transition-colors"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-medium text-[var(--ink)]">
                  分层立绘工程 (.psd)
                </span>
                <span className="px-1.5 py-0.5 text-[9px] border border-[var(--line)] text-[var(--grey)]">
                  Cubism Editor
                </span>
              </div>
              <div className="mt-0.5 text-[10px] text-[var(--grey)] leading-snug">
                按当前层级顺序打包全部透明图层与分组，适合 Photoshop / 官方编辑器精修
              </div>
            </button>
          </div>

          <div className="p-1.5 flex items-center justify-between gap-1.5 bg-[var(--soft)]/50">
            <button
              type="button"
              role="menuitem"
              onClick={() => {
                setOpen(false);
                onExportRigJson();
              }}
              className="flex-1 h-7 px-2 border border-[var(--line)] hover:border-[var(--ink)] bg-paper text-[10px] text-[var(--ink)] cursor-pointer transition-colors"
            >
              导出 rig.json
            </button>
            {legacyZipUrl && (
              <a
                href={legacyZipUrl}
                onClick={() => setOpen(false)}
                className="h-7 px-2 border border-[var(--line)] hover:border-[var(--ink)] bg-paper text-[10px] text-[var(--grey)] hover:text-[var(--ink)] inline-flex items-center transition-colors"
              >
                散件素材 ZIP
              </a>
            )}
          </div>
        </div>
      )}

      {lastToast && !open && (
        <div
          className={`absolute right-0 top-[calc(100%+6px)] z-40 max-w-[300px] px-2.5 py-1.5 border text-[10px] shadow-[0_6px_18px_rgba(0,0,0,0.08)] whitespace-nowrap ${
            lastToast.kind === 'ok'
              ? 'border-[var(--ink)] bg-paper text-[var(--ink)]'
              : 'border-red-600 bg-red-50 text-red-700'
          }`}
        >
          {lastToast.text}
        </div>
      )}
    </div>
  );
}
