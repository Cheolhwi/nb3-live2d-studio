import { useMemo, useRef, useState } from 'react';
import type { MotionClip, MotionPlaybackState } from '../types/live2d';

export interface MotionPanelProps {
  motions: MotionClip[];
  playback: MotionPlaybackState;
  draftQueue: string[];
  onPlaySingle: (clipId: string) => void;
  onPlayQueue: (clipIds: string[]) => void;
  onPlayDefaultCombo: () => void;
  onToggleLoop: () => void;
  onStop: () => void;
  onAddToQueue: (clipId: string) => void;
  onRemoveFromQueue: (index: number) => void;
  onClearQueue: () => void;
  onImportMotionFiles?: (
    files: FileList
  ) => Promise<{ imported: number; error?: string; label?: string }>;
  onLoadAiSample?: (
    kind: 'bvh' | 'arkit'
  ) => Promise<{ ok: boolean; error?: string; label?: string }>;
}

function getFormatBadge(motion: MotionClip): string | null {
  const fmt = motion.sourceFormat ?? (motion.source === 'motion3' ? 'motion3' : undefined);
  switch (fmt) {
    case 'bvh':
      return 'BVH';
    case 'kimodo':
      return 'KIMODO';
    case 'arkit':
      return 'ARKIT';
    case 'motion3':
      return 'M3';
    default:
      return null;
  }
}

export function MotionPanel({
  motions,
  playback,
  draftQueue,
  onPlaySingle,
  onPlayQueue,
  onPlayDefaultCombo,
  onToggleLoop,
  onStop,
  onAddToQueue,
  onRemoveFromQueue,
  onClearQueue,
  onImportMotionFiles,
  onLoadAiSample,
}: MotionPanelProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [importHint, setImportHint] = useState<string | null>(null);
  const [loadingSample, setLoadingSample] = useState<'bvh' | 'arkit' | null>(null);
  const hintTimerRef = useRef<number | null>(null);

  const showHint = (message: string) => {
    setImportHint(message);
    if (hintTimerRef.current !== null) {
      window.clearTimeout(hintTimerRef.current);
    }
    hintTimerRef.current = window.setTimeout(() => {
      setImportHint(null);
      hintTimerRef.current = null;
    }, 3200);
  };

  const triggerSample = async (kind: 'bvh' | 'arkit') => {
    if (!onLoadAiSample || loadingSample !== null) return;
    setLoadingSample(kind);
    try {
      const res = await onLoadAiSample(kind);
      if (res.error) {
        showHint(res.error);
      } else if (res.label) {
        showHint(`已加载并播放 ${res.label}`);
      }
    } catch (err) {
      showHint(err instanceof Error ? err.message : String(err));
    } finally {
      setLoadingSample(null);
    }
  };
  const motionById = useMemo(() => {
    const map = new Map<string, MotionClip>();
    for (const m of motions) {
      map.set(m.id, m);
    }
    return map;
  }, [motions]);

  const clampedProgress = Math.max(0, Math.min(100, Math.round(playback.progress * 100)));

  const statusText = playback.playing
    ? playback.queueIds.length > 1
      ? `连播 ${playback.queueIndex + 1}/${playback.queueIds.length}`
      : `播放中 ${clampedProgress}%`
    : `${motions.length} 套`;

  return (
    <div>
      {/* Header Row */}
      <div className="flex items-center justify-between gap-2 mb-2.5">
        <div className="flex items-baseline gap-1.5 min-w-0">
          <span className="text-[11px] text-[var(--grey)] shrink-0">动作触发</span>
          <span
            className={`num text-[11px] truncate ${
              playback.playing ? 'text-[var(--ink)] font-medium' : 'text-[var(--muted)]'
            }`}
          >
            {statusText}
          </span>
        </div>

        <div className="flex items-center gap-1 shrink-0">
          <button
            type="button"
            onClick={onToggleLoop}
            aria-pressed={playback.loop}
            className={`h-6 px-2 border text-[11px] leading-none cursor-pointer transition-colors ${
              playback.loop
                ? 'bg-[var(--ink)] text-white border-[var(--ink)]'
                : 'bg-paper text-[var(--grey)] border-[var(--line)] hover:border-[var(--ink)] hover:text-[var(--ink)]'
            }`}
          >
            循环
          </button>
          <button
            type="button"
            onClick={onStop}
            disabled={!playback.playing}
            className={`h-6 px-2 border text-[11px] leading-none transition-colors ${
              playback.playing
                ? 'bg-paper text-[var(--ink)] border-[var(--line)] hover:border-[var(--ink)] hover:bg-[var(--soft)] cursor-pointer'
                : 'bg-paper text-[var(--grey)] border-[var(--line)] opacity-35 cursor-default'
            }`}
          >
            停止
          </button>
        </div>
      </div>

      {/* 2-Column Motion Grid */}
      <div className="grid grid-cols-2 gap-1.5">
        {motions.map((motion) => {
          const isActive = playback.playing && playback.activeClipId === motion.id;
          const badge = getFormatBadge(motion);
          return (
            <div
              key={motion.id}
              className={`h-8 border flex overflow-hidden relative transition-colors ${
                isActive
                  ? 'border-[var(--ink)] bg-[var(--ink)] text-white'
                  : 'border-[var(--line)] bg-paper text-[var(--ink)] hover:border-[var(--ink)]'
              }`}
            >
              <button
                type="button"
                onClick={() => onPlaySingle(motion.id)}
                title={`${motion.description} (${motion.duration.toFixed(1)}s)`}
                className={`flex-1 min-w-0 px-2 flex items-center justify-between gap-1 text-left text-[12px] cursor-pointer relative transition-colors ${
                  isActive
                    ? 'bg-[var(--ink)] text-white font-medium'
                    : 'bg-paper text-[var(--ink)] hover:bg-[var(--soft)]'
                }`}
              >
                <span className="truncate">{motion.nameZh}</span>
                {badge && (
                  <span
                    className={`shrink-0 px-1 py-[1px] text-[9px] leading-none font-mono tracking-tight border ${
                      isActive
                        ? 'border-white/35 text-white/90 bg-white/10'
                        : 'border-[var(--line)] text-[var(--grey)] bg-[var(--soft)]'
                    }`}
                  >
                    {badge}
                  </span>
                )}
                {isActive && (
                  <span
                    aria-hidden="true"
                    className="absolute left-0 bottom-0 h-[2px] bg-white/60 pointer-events-none"
                    style={{ width: `${clampedProgress}%` }}
                  />
                )}
              </button>
              <button
                type="button"
                onClick={() => onAddToQueue(motion.id)}
                title="加入串联队列"
                aria-label={`将${motion.nameZh}加入串联队列`}
                className={`w-6 shrink-0 border-l flex items-center justify-center text-[11px] cursor-pointer transition-colors ${
                  isActive
                    ? 'border-white/20 bg-[var(--ink)] text-white/80 hover:text-white hover:bg-white/10'
                    : 'border-[var(--line)] bg-paper text-[var(--grey)] hover:bg-[var(--soft)] hover:text-[var(--ink)]'
                }`}
              >
                +
              </button>
            </div>
          );
        })}
      </div>

      {/* Chained Sequence Bar */}
      <div className="flex items-center gap-1.5 mt-2">
        {draftQueue.length > 0 ? (
          <>
            <button
              type="button"
              onClick={() => onPlayQueue(draftQueue)}
              className="flex-1 h-7 px-2.5 border border-[var(--ink)] bg-[var(--ink)] text-white text-[11px] font-medium cursor-pointer hover:opacity-85 transition-opacity num"
            >
              串联播放 ({draftQueue.length})
            </button>
            <button
              type="button"
              onClick={onClearQueue}
              className="h-7 px-2 border border-[var(--line)] bg-paper text-[11px] text-[var(--grey)] hover:border-[var(--ink)] hover:text-[var(--ink)] cursor-pointer transition-colors"
            >
              清空
            </button>
          </>
        ) : (
          <button
            type="button"
            onClick={onPlayDefaultCombo}
            className="flex-1 h-7 px-2.5 border border-[var(--line)] bg-paper text-[var(--ink)] text-[11px] font-medium cursor-pointer hover:border-[var(--ink)] hover:bg-[var(--soft)] transition-colors"
          >
            一键连播演示
          </button>
        )}
        {onImportMotionFiles && (
          <>
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              title="支持 Live2D .motion3.json、BVH 骨骼动捕、Kimodo JSON、Audio2Face ARKit-52 CSV/JSON"
              className="h-7 px-2 border border-[var(--line)] bg-paper text-[11px] text-[var(--grey)] hover:border-[var(--ink)] hover:text-[var(--ink)] cursor-pointer transition-colors shrink-0"
            >
              导入动作
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept=".json,.bvh,.csv"
              multiple
              className="hidden"
              onChange={async (e) => {
                const files = e.target.files;
                if (!files || files.length === 0) return;
                const res = await onImportMotionFiles(files);
                e.target.value = '';
                if (res.error) {
                  showHint(res.error);
                } else if (res.imported > 0) {
                  showHint(
                    res.label
                      ? `已导入 ${res.imported} 个动作（${res.label}）`
                      : `已导入 ${res.imported} 个动作文件`
                  );
                }
              }}
            />
          </>
        )}
      </div>

      {/* Compact 2-Button AI Motion Bridge Sample Strip */}
      {onLoadAiSample && (
        <div className="mt-2 pt-2 border-t border-[var(--line)]">
          <div className="flex items-center justify-between mb-1.5">
            <span className="text-[10px] tracking-[0.02em] text-[var(--muted)]">AI 动作桥接示例</span>
            <span className="num text-[10px] text-[var(--muted)]">BVH / ARKit-52</span>
          </div>
          <div className="grid grid-cols-2 gap-1.5">
            <button
              type="button"
              disabled={loadingSample !== null}
              onClick={() => triggerSample('bvh')}
              title="加载并播放 30fps BVH 上半身骨骼动捕示例（含 3 节脊柱 LBS 与手臂重定向）"
              className="h-7 px-2 border border-[var(--line)] bg-paper text-[11px] text-[var(--ink)] hover:border-[var(--ink)] hover:bg-[var(--soft)] disabled:opacity-50 cursor-pointer transition-colors truncate"
            >
              {loadingSample === 'bvh' ? '加载中…' : 'BVH 骨骼示例'}
            </button>
            <button
              type="button"
              disabled={loadingSample !== null}
              onClick={() => triggerSample('arkit')}
              title="加载并播放 NVIDIA Audio2Face ARKit-52 面捕 CSV 示例"
              className="h-7 px-2 border border-[var(--line)] bg-paper text-[11px] text-[var(--ink)] hover:border-[var(--ink)] hover:bg-[var(--soft)] disabled:opacity-50 cursor-pointer transition-colors truncate"
            >
              {loadingSample === 'arkit' ? '加载中…' : 'ARKit 52 示例'}
            </button>
          </div>
        </div>
      )}

      {importHint && (
        <div className="mt-1.5 text-[10px] text-[var(--grey)] truncate">{importHint}</div>
      )}

      {/* Sequence Chips List */}
      {draftQueue.length > 0 && (
        <div className="flex flex-wrap gap-1 mt-1.5">
          {draftQueue.map((clipId, idx) => {
            const clip = motionById.get(clipId);
            const label = clip ? clip.nameZh : clipId;
            const stepNum = String(idx + 1).padStart(2, '0');
            const isActiveStep =
              playback.playing &&
              playback.queueIds.length > 1 &&
              playback.queueIndex === idx &&
              playback.queueIds[idx] === clipId;

            return (
              <span
                key={`${clipId}-${idx}`}
                className={`inline-flex items-center gap-1 h-6 pl-1.5 pr-1 border text-[11px] leading-none transition-colors ${
                  isActiveStep
                    ? 'bg-[var(--ink)] text-white border-[var(--ink)]'
                    : 'bg-[var(--soft)] text-[var(--ink)] border-[var(--line)]'
                }`}
              >
                <span className={`num text-[10px] ${isActiveStep ? 'text-white/70' : 'text-[var(--muted)]'}`}>
                  {stepNum}
                </span>
                <span className="truncate max-w-[120px]">{label}</span>
                <button
                  type="button"
                  onClick={() => onRemoveFromQueue(idx)}
                  title="从队列移除"
                  aria-label={`移除第 ${idx + 1} 步 ${label}`}
                  className={`w-4 h-4 inline-flex items-center justify-center cursor-pointer transition-colors ${
                    isActiveStep
                      ? 'text-white/75 hover:text-white'
                      : 'text-[var(--grey)] hover:text-[var(--ink)]'
                  }`}
                >
                  ×
                </button>
              </span>
            );
          })}
        </div>
      )}
    </div>
  );
}
