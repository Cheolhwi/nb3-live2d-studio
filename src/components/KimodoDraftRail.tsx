import type { MotionClip, MotionPlaybackState } from '../types/live2d';

export interface KimodoDraftEntry {
  savedId: string;
  clip: MotionClip;
  prompt: string;
  createdAt: string;
  frames: number;
}

export interface KimodoDraftRailProps {
  drafts: KimodoDraftEntry[];
  playback: MotionPlaybackState;
  generating: boolean;
  onPreview: (clipId: string) => void;
  onPromote: (savedId: string) => Promise<void>;
  onDelete: (savedId: string) => Promise<void>;
  onClearAll: () => Promise<void>;
  onClose: () => void;
}

function cleanLabel(name: string): string {
  const stripped = name.replace(/^Kimodo:\s*/i, '').trim();
  return stripped || name;
}

export function KimodoDraftRail({
  drafts,
  playback,
  generating,
  onPreview,
  onPromote,
  onDelete,
  onClearAll,
  onClose,
}: KimodoDraftRailProps) {
  const clampedProgress = Math.max(0, Math.min(100, Math.round(playback.progress * 100)));

  return (
    <aside
      aria-label="Kimodo 待选动作栏"
      className="hidden md:flex flex-col w-[228px] shrink-0 h-full border-r border-[var(--line)] bg-paper z-20"
    >
      <div className="h-10 px-3.5 border-b border-[var(--line)] flex items-center justify-between gap-2 shrink-0">
        <div className="flex items-baseline gap-1.5 min-w-0">
          <span className="text-[12px] font-bold text-[var(--ink)] truncate">待选动作</span>
          <span className="num text-[10px] text-[var(--muted)] shrink-0">{drafts.length}</span>
        </div>
        <div className="flex items-center gap-1.5 shrink-0">
          {drafts.length > 0 && (
            <button
              type="button"
              onClick={() => void onClearAll()}
              title="清空全部未添加的待选动作"
              className="text-[10px] text-[var(--grey)] hover:text-[var(--ink)] cursor-pointer transition-colors"
            >
              清空
            </button>
          )}
          <button
            type="button"
            onClick={onClose}
            title="收起待选动作栏"
            className="text-[11px] text-[var(--grey)] hover:text-[var(--ink)] cursor-pointer transition-colors"
          >
            ← 收起
          </button>
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-3 space-y-1.5">
        {generating && (
          <div className="px-2.5 py-2 border border-dashed border-[var(--ink)] bg-[var(--soft)] text-[11px] text-[var(--ink)]">
            正在生成新动作…
          </div>
        )}

        {drafts.length === 0 && !generating ? (
          <div className="py-8 px-2 text-center text-[11px] text-[var(--muted)] leading-relaxed">
            暂无待选动作
            <div className="mt-1 text-[10px]">
              在左侧 Kimodo 生成后将显示在此处，确认点「+」才加入表情盘
            </div>
          </div>
        ) : (
          drafts.map((entry) => {
            const isActive = playback.playing && playback.activeClipId === entry.clip.id;
            const title = cleanLabel(entry.clip.nameZh || entry.prompt);
            return (
              <div
                key={entry.savedId}
                className={`border flex items-stretch overflow-hidden relative transition-colors ${
                  isActive
                    ? 'border-[var(--ink)] bg-[var(--ink)] text-white'
                    : 'border-[var(--line)] bg-paper text-[var(--ink)] hover:border-[var(--ink)]'
                }`}
              >
                <button
                  type="button"
                  onClick={() => onPreview(entry.clip.id)}
                  title={`点击预览：${entry.prompt} (${entry.clip.duration.toFixed(1)}s)`}
                  className={`flex-1 min-w-0 px-2.5 py-2 text-left cursor-pointer relative transition-colors ${
                    isActive
                      ? 'bg-[var(--ink)] text-white'
                      : 'bg-paper text-[var(--ink)] hover:bg-[var(--soft)]'
                  }`}
                >
                  <div className="text-[12px] font-medium truncate leading-tight">{title}</div>
                  <div
                    className={`mt-0.5 text-[10px] num flex items-center gap-1.5 ${
                      isActive ? 'text-white/70' : 'text-[var(--muted)]'
                    }`}
                  >
                    <span>{entry.clip.duration.toFixed(1)}s</span>
                    <span>·</span>
                    <span>{entry.frames}f</span>
                  </div>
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
                  onClick={() => void onPromote(entry.savedId)}
                  title={`添加到表情盘「${title}」`}
                  aria-label={`确认将${title}添加到表情盘`}
                  className={`w-7 shrink-0 border-l flex items-center justify-center text-[13px] font-medium cursor-pointer transition-colors ${
                    isActive
                      ? 'border-white/20 bg-[var(--ink)] text-white hover:bg-white/15'
                      : 'border-[var(--line)] bg-paper text-[var(--ink)] hover:bg-[var(--ink)] hover:text-white'
                  }`}
                >
                  +
                </button>

                <button
                  type="button"
                  onClick={() => void onDelete(entry.savedId)}
                  title={`移除「${title}」`}
                  aria-label={`移除待选动作${title}`}
                  className={`w-7 shrink-0 border-l flex items-center justify-center text-[13px] cursor-pointer transition-colors ${
                    isActive
                      ? 'border-white/20 bg-[var(--ink)] text-white/75 hover:text-white hover:bg-white/15'
                      : 'border-[var(--line)] bg-paper text-[var(--grey)] hover:bg-[var(--soft)] hover:text-[var(--ink)]'
                  }`}
                >
                  ×
                </button>
              </div>
            );
          })
        )}
      </div>

      <div className="px-3.5 py-2 border-t border-[var(--line)] text-[10px] text-[var(--muted)] shrink-0">
        点击预览 · + 加入表情盘 · × 移除
      </div>
    </aside>
  );
}
