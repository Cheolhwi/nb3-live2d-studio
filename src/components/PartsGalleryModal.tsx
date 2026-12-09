import { useMemo, useState } from 'react';
import { X, Download, Layers } from 'lucide-react';
import type { Live2DPartMeta } from '../types/live2d';

interface Props {
  parts: Live2DPartMeta[];
  onClose: () => void;
}

const GROUPS = [
  { id: 'all', label: '全部 (43)' },
  { id: 'hair', label: '头发' },
  { id: 'head', label: '头部与双耳' },
  { id: 'face', label: '五官微件' },
  { id: 'body', label: '躯干与服饰' },
  { id: 'accessory', label: '配饰与尾巴' },
] as const;

export function PartsGalleryModal({ parts, onClose }: Props) {
  const [group, setGroup] = useState<string>('all');
  const [selected, setSelected] = useState<Live2DPartMeta | null>(null);

  const filtered = useMemo(
    () => (group === 'all' ? parts : parts.filter((p) => p.group === group)),
    [parts, group]
  );

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/75 backdrop-blur-md p-4"
      onClick={onClose}
    >
      <div
        className="relative flex flex-col w-full max-w-5xl max-h-[88vh] rounded-2xl border border-white/10 bg-slate-900/95 shadow-2xl overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center justify-between px-5 py-3.5 border-b border-white/10">
          <div className="flex items-center gap-2.5">
            <Layers className="w-4 h-4 text-emerald-400" />
            <h2 className="text-sm font-semibold text-slate-100">
              Nano Banana 3 拆件图鉴（共 {parts.length} 个独立 RGBA 部件）
            </h2>
          </div>
          <button
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-white/10 transition-colors cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Group filter tabs */}
        <div className="flex flex-wrap gap-1.5 px-5 py-2.5 border-b border-white/5 bg-slate-950/40">
          {GROUPS.map((g) => (
            <button
              key={g.id}
              onClick={() => setGroup(g.id)}
              className={`px-3 py-1 rounded-full text-xs font-medium transition-colors cursor-pointer ${
                group === g.id
                  ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-400/40'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-white/5 border border-transparent'
              }`}
            >
              {g.label}
            </button>
          ))}
        </div>

        {/* Grid */}
        <div className="flex-1 overflow-y-auto p-5 grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 gap-3">
          {filtered.map((p) => (
            <button
              key={p.id}
              onClick={() => setSelected(p)}
              className="group flex flex-col rounded-xl border border-white/10 bg-slate-950/60 hover:border-emerald-400/50 transition-all overflow-hidden text-left cursor-pointer"
            >
              <div className="relative h-28 w-full checker-bg flex items-center justify-center p-2">
                <img
                  src={p.src}
                  alt={p.nameZh}
                  className="max-h-full max-w-full object-contain drop-shadow"
                  loading="lazy"
                />
                <span className="absolute top-1.5 left-1.5 px-1.5 py-0.5 rounded bg-slate-950/80 text-[10px] font-mono text-emerald-300">
                  z:{p.zIndex}
                </span>
                {p.clipBy && (
                  <span className="absolute top-1.5 right-1.5 px-1.5 py-0.5 rounded bg-indigo-500/30 border border-indigo-400/40 text-[9px] text-indigo-200">
                    Stencil
                  </span>
                )}
              </div>
              <div className="p-2.5">
                <div className="text-xs font-medium text-slate-100 truncate">{p.nameZh}</div>
                <div className="text-[10px] font-mono text-slate-400 truncate mt-0.5">
                  {p.id} · {p.bounds.w}×{p.bounds.h}
                </div>
              </div>
            </button>
          ))}
        </div>

        {/* Detail Lightbox */}
        {selected && (
          <div
            className="absolute inset-0 z-10 flex items-center justify-center bg-slate-950/85 backdrop-blur-sm p-6"
            onClick={() => setSelected(null)}
          >
            <div
              className="w-full max-w-md rounded-2xl border border-white/15 bg-slate-900 p-5 shadow-2xl"
              onClick={(e) => e.stopPropagation()}
            >
              <div className="flex items-center justify-between mb-3">
                <div>
                  <div className="text-sm font-semibold text-white">{selected.nameZh}</div>
                  <div className="text-xs font-mono text-slate-400">{selected.id}</div>
                </div>
                <button
                  onClick={() => setSelected(null)}
                  className="p-1 rounded-lg text-slate-400 hover:text-white hover:bg-white/10 cursor-pointer"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
              <div className="h-64 w-full rounded-xl checker-bg flex items-center justify-center p-4 border border-white/10">
                <img
                  src={selected.src}
                  alt={selected.nameZh}
                  className="max-h-full max-w-full object-contain"
                />
              </div>
              <div className="mt-4 grid grid-cols-2 gap-2 text-xs text-slate-300 font-mono bg-slate-950/70 rounded-xl p-3 border border-white/5">
                <div>zIndex: {selected.zIndex}</div>
                <div>尺寸: {selected.bounds.w}×{selected.bounds.h}px</div>
                <div>坐标: ({selected.bounds.x}, {selected.bounds.y})</div>
                <div>网格: {selected.meshCols}×{selected.meshRows}</div>
                <div>枢轴: [{selected.pivot[0].toFixed(3)}, {selected.pivot[1].toFixed(3)}]</div>
                <div>蒙版: {selected.clipBy ?? '无'}</div>
              </div>
              <div className="mt-4 flex justify-end">
                <a
                  href={selected.src}
                  download={`${selected.id}.png`}
                  className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 text-xs font-semibold transition-colors"
                >
                  <Download className="w-3.5 h-3.5" />
                  下载该部件 PNG
                </a>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
