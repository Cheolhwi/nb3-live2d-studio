import { useEffect, useRef, useState } from 'react';
import type { HandSwapSide, Live2DPartMeta } from '../types/live2d';

export interface HandSwapPanelProps {
  handSwapParts: Live2DPartMeta[];
  activePropSwapId: string | null;
  serverOnline: boolean;
  generating: boolean;
  onSelectPropSwap: (partId: string | null) => void;
  onGenerateSwap: (req: {
    side: HandSwapSide;
    label: string;
    prompt: string;
  }) => Promise<{ ok: boolean; error?: string; label?: string }>;
  onDeleteSwap: (partId: string) => Promise<{ ok: boolean; error?: string }>;
}

interface QuickPreset {
  label: string;
  side: HandSwapSide;
  prompt: string;
}

const PROP_PRESETS: readonly QuickPreset[] = [
  {
    label: '握游戏手柄',
    side: 'both',
    prompt:
      '双手抬高至胸口上方正在玩游戏地握着一台精致游戏手柄（游玩朝向：手柄正面按键与摇杆朝向角色自己，镜头只看到手柄背面外壳与顶部L/R肩键，双肘收拢在肋骨两侧不下垂，食指自然搭在顶部肩键上）',
  },
  {
    label: '举麦克风',
    side: 'left',
    prompt: '左手高高抬起，将一支精致复古麦克风举在下巴与嘴角旁准备唱歌，手肘向上自然弯曲',
  },
  {
    label: '捧奶茶杯',
    side: 'both',
    prompt: '双手抬高至胸口上方（锁骨下方）捧着一杯插着吸管的精致透明奶茶杯，吸管靠近下巴，手肘自然收拢不要下垂',
  },
];

const SIDE_OPTIONS: ReadonlyArray<{ id: HandSwapSide; label: string }> = [
  { id: 'left', label: '换左手' },
  { id: 'right', label: '换右手' },
  { id: 'both', label: '换双手' },
];

function sideBadge(side: HandSwapSide): string {
  return side === 'left' ? '左' : side === 'right' ? '右' : '双';
}

export function HandSwapPanel({
  handSwapParts,
  activePropSwapId,
  serverOnline,
  generating,
  onSelectPropSwap,
  onGenerateSwap,
  onDeleteSwap,
}: HandSwapPanelProps) {
  const [side, setSide] = useState<HandSwapSide>('both');
  const [prompt, setPrompt] = useState('');
  const [label, setLabel] = useState('');
  const [statusMsg, setStatusMsg] = useState<{ kind: 'ok' | 'err'; text: string } | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const confirmTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (confirmTimerRef.current !== null) {
        window.clearTimeout(confirmTimerRef.current);
      }
    };
  }, []);

  const canSubmit = serverOnline && !generating && prompt.trim().length > 0;

  const handleSubmit = async () => {
    if (!canSubmit) return;
    setStatusMsg(null);
    const cleanPrompt = prompt.trim();
    const cleanLabel =
      label.trim() ||
      cleanPrompt
        .replace(/[，。！？、,.!?（）()]/g, ' ')
        .trim()
        .slice(0, 10);
    const res = await onGenerateSwap({
      side,
      label: cleanLabel,
      prompt: cleanPrompt,
    });
    if (res.ok) {
      setStatusMsg({
        kind: 'ok',
        text: `已绘制并切换「${res.label || cleanLabel}」（导出 VTS 自动生成切换热键）`,
      });
      setPrompt('');
      setLabel('');
    } else {
      setStatusMsg({
        kind: 'err',
        text: res.error || '手持道具绘制失败',
      });
    }
  };

  const handleDelete = async (partId: string, name: string) => {
    if (deletingId) return;
    if (confirmDeleteId !== partId) {
      setConfirmDeleteId(partId);
      if (confirmTimerRef.current !== null) {
        window.clearTimeout(confirmTimerRef.current);
      }
      confirmTimerRef.current = window.setTimeout(() => {
        setConfirmDeleteId((cur) => (cur === partId ? null : cur));
        confirmTimerRef.current = null;
      }, 3200);
      return;
    }
    if (confirmTimerRef.current !== null) {
      window.clearTimeout(confirmTimerRef.current);
      confirmTimerRef.current = null;
    }
    setConfirmDeleteId(null);
    setDeletingId(partId);
    setStatusMsg(null);
    try {
      const res = await onDeleteSwap(partId);
      if (res.ok) {
        setStatusMsg({ kind: 'ok', text: `已删除「${name}」` });
      } else {
        setStatusMsg({ kind: 'err', text: res.error || '删除失败' });
      }
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <div className="pt-4 border-t border-[var(--line)]">
      {/* Header */}
      <div className="flex items-baseline justify-between gap-2 mb-2">
        <span className="text-[11px] text-[var(--grey)]">AI 手持道具</span>
        <span className="num text-[10px] text-[var(--muted)]">
          Nano Banana 3 · {handSwapParts.length} 套
        </span>
      </div>

      {/* Existing Prop Swaps (Direct Instant Toggle) */}
      {handSwapParts.length > 0 && (
        <div className="grid grid-cols-2 gap-1.5 mb-2.5">
          <button
            type="button"
            onClick={() => onSelectPropSwap(null)}
            className={`h-8 px-2 border text-left text-[12px] cursor-pointer transition-colors truncate ${
              activePropSwapId === null
                ? 'border-[var(--ink)] bg-[var(--ink)] text-white font-medium'
                : 'border-[var(--line)] bg-paper text-[var(--ink)] hover:border-[var(--ink)] hover:bg-[var(--soft)]'
            }`}
          >
            默认双手
          </button>
          {handSwapParts.map((part) => {
            const active = activePropSwapId === part.id;
            const swapLabel =
              part.handSwap?.label || part.name.replace(/^(换手|道具|动作)\s*·\s*/, '');
            const swapSide = part.handSwap?.side || 'both';
            return (
              <div
                key={part.id}
                className={`h-8 border flex overflow-hidden transition-colors ${
                  active
                    ? 'border-[var(--ink)] bg-[var(--ink)] text-white'
                    : 'border-[var(--line)] bg-paper text-[var(--ink)] hover:border-[var(--ink)]'
                }`}
              >
                <button
                  type="button"
                  onClick={() => onSelectPropSwap(active ? null : part.id)}
                  title={`${swapLabel}（直接切换 · ${part.handSwap?.prompt || ''}）`}
                  className={`flex-1 min-w-0 px-2 flex items-center justify-between gap-1 text-left text-[12px] cursor-pointer transition-colors ${
                    active
                      ? 'bg-[var(--ink)] text-white font-medium'
                      : 'bg-paper text-[var(--ink)] hover:bg-[var(--soft)]'
                  }`}
                >
                  <span className="truncate">{swapLabel}</span>
                  <span
                    className={`shrink-0 px-1 py-[1px] text-[9px] leading-none border ${
                      active
                        ? 'border-white/35 text-white/90 bg-white/10'
                        : 'border-[var(--line)] text-[var(--grey)] bg-[var(--soft)]'
                    }`}
                  >
                    {sideBadge(swapSide)}
                  </span>
                </button>
                <button
                  type="button"
                  disabled={deletingId === part.id}
                  onClick={() => void handleDelete(part.id, swapLabel)}
                  title={
                    confirmDeleteId === part.id
                      ? `再次点击永久删除「${swapLabel}」`
                      : `删除「${swapLabel}」`
                  }
                  aria-label={`删除道具图层 ${swapLabel}`}
                  className={`shrink-0 border-l flex items-center justify-center cursor-pointer transition-colors ${
                    confirmDeleteId === part.id
                      ? 'px-1.5 bg-red-600 text-white border-red-600 text-[10px] font-medium'
                      : active
                        ? 'w-5 border-white/20 bg-[var(--ink)] text-white/75 hover:text-white hover:bg-white/10 text-[11px]'
                        : 'w-5 border-[var(--line)] bg-paper text-[var(--grey)] hover:bg-[var(--soft)] hover:text-[var(--ink)] text-[11px]'
                  }`}
                >
                  {confirmDeleteId === part.id ? '删?' : '×'}
                </button>
              </div>
            );
          })}
        </div>
      )}

      {/* Quick Inspiration Chips */}
      <div className="flex flex-wrap gap-1 mb-2">
        {PROP_PRESETS.map((preset) => (
          <button
            key={preset.label}
            type="button"
            disabled={generating}
            onClick={() => {
              setSide(preset.side);
              setLabel(preset.label);
              setPrompt(preset.prompt);
              setStatusMsg(null);
            }}
            className="h-6 px-1.5 border border-[var(--line)] bg-paper text-[10px] text-[var(--grey)] hover:border-[var(--ink)] hover:text-[var(--ink)] hover:bg-[var(--soft)] disabled:opacity-45 cursor-pointer transition-colors"
          >
            {preset.label}
          </button>
        ))}
      </div>

      {/* Prompt Input */}
      <input
        type="text"
        value={prompt}
        disabled={generating}
        onChange={(e) => {
          setPrompt(e.target.value);
          if (label && !PROP_PRESETS.some((p) => p.prompt === e.target.value)) {
            setLabel('');
          }
        }}
        onKeyDown={(e) => {
          if (e.key === 'Enter' && !e.nativeEvent.isComposing && canSubmit) {
            e.preventDefault();
            void handleSubmit();
          }
        }}
        placeholder="描述手持道具，如：双手握游戏手柄、左手举麦克风…"
        aria-label="Nano Banana 3 手持道具描述"
        className="w-full h-8 px-2.5 border border-[var(--line)] bg-paper text-[11px] text-[var(--ink)] placeholder:text-[var(--muted)] focus:outline-none focus:border-[var(--ink)] transition-colors"
      />

      {/* Side Selector + Generate CTA */}
      <div className="flex items-center gap-1.5 mt-1.5">
        <div className="inline-flex shrink-0" role="group" aria-label="替换手部范围">
          {SIDE_OPTIONS.map((opt, idx) => {
            const active = side === opt.id;
            return (
              <button
                key={opt.id}
                type="button"
                disabled={generating}
                aria-pressed={active}
                onClick={() => setSide(opt.id)}
                className={`h-7 px-2 border text-[10px] leading-none cursor-pointer transition-colors ${
                  idx > 0 ? '-ml-px' : ''
                } ${
                  active
                    ? 'relative z-10 bg-[var(--ink)] text-white border-[var(--ink)]'
                    : 'bg-paper text-[var(--grey)] border-[var(--line)] hover:border-[var(--ink)] hover:text-[var(--ink)] hover:relative hover:z-10'
                }`}
              >
                {opt.label}
              </button>
            );
          })}
        </div>

        <button
          type="button"
          disabled={!canSubmit}
          onClick={() => void handleSubmit()}
          className={`flex-1 min-w-0 h-7 px-2 border text-[11px] leading-none font-medium truncate transition-colors ${
            canSubmit
              ? 'border-[var(--ink)] bg-[var(--ink)] text-white hover:opacity-85 cursor-pointer'
              : 'border-[var(--line)] bg-paper text-[var(--grey)] opacity-45 cursor-default'
          }`}
        >
          {generating ? 'NB3 绘制中 (2步)…' : 'NB3 绘制道具'}
        </button>
      </div>

      {!serverOnline && (
        <div className="mt-1.5 text-[10px] text-[var(--muted)]">
          需先启动本地后端（<code className="font-mono text-[var(--ink)]">npm run studio</code>）以调用 Nano Banana 3
        </div>
      )}

      {statusMsg && (
        <div
          className={`mt-1.5 text-[10px] leading-snug ${
            statusMsg.kind === 'err' ? 'text-red-700' : 'text-[var(--grey)]'
          }`}
        >
          {statusMsg.text}
        </div>
      )}
    </div>
  );
}
