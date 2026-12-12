import { forwardRef, useEffect, useImperativeHandle, useRef } from 'react';
import type { LipSyncStatus, LipSyncVowel } from '../engine/lipSync';
import { SwissSlider } from './SwissSlider';

export interface LipSyncPanelHandle {
  updateLive: (bars: ArrayLike<number>, vowel: LipSyncVowel) => void;
  resetVisual: () => void;
}

export interface LipSyncPanelProps {
  status: LipSyncStatus;
  waveformBars?: number[];
  activeVowel?: LipSyncVowel;
  suspendedReason?: string | null;
  onToggleMic: () => void;
  onLoadAudioFile: (file: File) => void;
  onStop: () => void;
  onSensitivityChange: (value: number) => void;
}

const WAVEFORM_BAR_COUNT = 24;
const MIN_BAR_SCALE = 0.08;
const MIN_BAR_SCALE_Q = 80;
const IDLE_SCALE_TRANSFORM = 'scaleY(0.080)';
const IDLE_BAR_STYLE = {
  transform: IDLE_SCALE_TRANSFORM,
  backgroundColor: 'var(--line-strong)',
} as const;
const BAR_INDICES = Array.from({ length: WAVEFORM_BAR_COUNT }, (_, idx) => idx);

function getStatusPill(
  status: LipSyncStatus,
  activeVowel: LipSyncVowel,
  suspendedReason?: string | null
): {
  label: string;
  className: string;
} {
  if (suspendedReason && (status.mode === 'mic' || status.mode === 'file')) {
    return {
      label: '已暂停',
      className: 'border-[var(--ink)] bg-[var(--soft)] text-[var(--ink)]',
    };
  }
  if (status.mode === 'mic') {
    return {
      label: `MIC · ${activeVowel}`,
      className: 'border-[#000000] bg-[#000000] text-white',
    };
  }
  if (status.mode === 'file') {
    return {
      label: status.isPaused ? 'AUDIO · 暂停' : `AUDIO · ${activeVowel}`,
      className: status.isPaused
        ? 'border-[var(--ink)] bg-[var(--soft)] text-[var(--ink)]'
        : 'border-[#000000] bg-[#000000] text-white',
    };
  }
  if (status.mode === 'error') {
    return {
      label: '异常',
      className: 'border-[var(--ink)] bg-paper text-[var(--ink)]',
    };
  }
  return {
    label: '待机',
    className: 'border-[var(--line)] bg-[var(--soft)] text-[var(--muted)]',
  };
}

export const LipSyncPanel = forwardRef<LipSyncPanelHandle, LipSyncPanelProps>(
  function LipSyncPanel(
    {
      status,
      waveformBars,
      activeVowel,
      suspendedReason,
      onToggleMic,
      onLoadAudioFile,
      onStop,
      onSensitivityChange,
    },
    ref
  ) {
    const fileInputRef = useRef<HTMLInputElement | null>(null);
    const statusPillRef = useRef<HTMLSpanElement | null>(null);
    const barElsRef = useRef<Array<HTMLDivElement | null>>(
      new Array<HTMLDivElement | null>(WAVEFORM_BAR_COUNT).fill(null)
    );
    const lastScalesRef = useRef<Int16Array | null>(null);
    const lastSignalsRef = useRef<Uint8Array | null>(null);
    const resolvedVowel: LipSyncVowel = activeVowel ?? 'REST';
    const lastVowelRef = useRef<LipSyncVowel>(resolvedVowel);

    const liveMetaRef = useRef({
      mode: status.mode,
      isPaused: status.isPaused,
      suspendedReason: suspendedReason ?? null,
    });
    liveMetaRef.current.mode = status.mode;
    liveMetaRef.current.isPaused = status.isPaused;
    liveMetaRef.current.suspendedReason = suspendedReason ?? null;

    useEffect(() => {
      lastVowelRef.current = resolvedVowel;
    }, [status.mode, status.isPaused, suspendedReason, resolvedVowel]);

    useImperativeHandle(
      ref,
      () => ({
        updateLive(bars: ArrayLike<number>, vowel: LipSyncVowel): void {
          let prevScales = lastScalesRef.current;
          if (!prevScales) {
            prevScales = new Int16Array(WAVEFORM_BAR_COUNT);
            prevScales.fill(MIN_BAR_SCALE_Q);
            lastScalesRef.current = prevScales;
          }
          let prevSignals = lastSignalsRef.current;
          if (!prevSignals) {
            prevSignals = new Uint8Array(WAVEFORM_BAR_COUNT);
            lastSignalsRef.current = prevSignals;
          }

          const barEls = barElsRef.current;
          const len = bars.length;

          for (let i = 0; i < WAVEFORM_BAR_COUNT; i++) {
            const el = barEls[i];
            if (!el) continue;
            const raw = i < len ? bars[i] : 0;
            const level = Number.isFinite(raw) ? (raw < 0 ? 0 : raw > 1 ? 1 : raw) : 0;
            const scale = level > MIN_BAR_SCALE ? level : MIN_BAR_SCALE;
            const qScale = Math.round(scale * 1000);
            if (qScale !== prevScales[i]) {
              prevScales[i] = qScale;
              el.style.transform = `scaleY(${scale.toFixed(3)})`;
            }
            const signal = level > 0.02 ? 1 : 0;
            if (signal !== prevSignals[i]) {
              prevSignals[i] = signal;
              el.style.backgroundColor = signal ? '#000000' : 'var(--line-strong)';
            }
          }

          const meta = liveMetaRef.current;
          if (
            vowel !== lastVowelRef.current &&
            !meta.suspendedReason &&
            (meta.mode === 'mic' || (meta.mode === 'file' && !meta.isPaused))
          ) {
            lastVowelRef.current = vowel;
            const pillEl = statusPillRef.current;
            if (pillEl) {
              pillEl.textContent = meta.mode === 'mic' ? `MIC · ${vowel}` : `AUDIO · ${vowel}`;
            }
          }
        },

        resetVisual(): void {
          const prevScales = lastScalesRef.current;
          const prevSignals = lastSignalsRef.current;
          const barEls = barElsRef.current;

          for (let i = 0; i < WAVEFORM_BAR_COUNT; i++) {
            if (prevScales) prevScales[i] = MIN_BAR_SCALE_Q;
            if (prevSignals) prevSignals[i] = 0;
            const el = barEls[i];
            if (!el) continue;
            el.style.transform = IDLE_SCALE_TRANSFORM;
            el.style.backgroundColor = 'var(--line-strong)';
          }

          const meta = liveMetaRef.current;
          if (
            lastVowelRef.current !== 'REST' &&
            !meta.suspendedReason &&
            (meta.mode === 'mic' || (meta.mode === 'file' && !meta.isPaused))
          ) {
            lastVowelRef.current = 'REST';
            const pillEl = statusPillRef.current;
            if (pillEl) {
              pillEl.textContent = meta.mode === 'mic' ? 'MIC · REST' : 'AUDIO · REST';
            }
          } else {
            lastVowelRef.current = 'REST';
          }
        },
      }),
      []
    );

    const isRunning = status.active || status.mode === 'mic' || status.mode === 'file';
    const pill = getStatusPill(status, resolvedVowel, suspendedReason);

    return (
      <div className="border border-[var(--line)] bg-paper p-2.5">
        {/* Header Row */}
        <div className="flex items-center justify-between gap-2 mb-2">
          <div className="flex items-center gap-1.5 min-w-0">
            <span className="text-[11px] font-medium text-[var(--ink)] shrink-0">音频口型同步</span>
            <span
              ref={statusPillRef}
              className={`num px-1.5 py-0.5 border text-[10px] leading-none tracking-[0.02em] truncate ${pill.className}`}
            >
              {pill.label}
            </span>
          </div>

          {isRunning && (
            <button
              type="button"
              onClick={onStop}
              className="h-6 px-2 border border-[var(--line)] bg-paper text-[11px] leading-none text-[var(--ink)] hover:border-[var(--ink)] hover:bg-[var(--soft)] cursor-pointer transition-colors shrink-0"
            >
              停止
            </button>
          )}
        </div>

        {/* Mode Controls */}
        <div className="grid grid-cols-2 gap-1.5 mb-2">
          <button
            type="button"
            onClick={onToggleMic}
            aria-pressed={status.mode === 'mic'}
            className={`h-7 px-2 border text-[11px] leading-none cursor-pointer transition-colors ${
              status.mode === 'mic'
                ? 'border-[#000000] bg-[#000000] text-white font-medium'
                : 'border-[var(--line)] bg-paper text-[var(--ink)] hover:border-[var(--ink)] hover:bg-[var(--soft)]'
            }`}
          >
            麦克风口型
          </button>

          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            aria-pressed={status.mode === 'file'}
            className={`h-7 px-2 border text-[11px] leading-none cursor-pointer transition-colors ${
              status.mode === 'file'
                ? 'border-[#000000] bg-[#000000] text-white font-medium'
                : 'border-[var(--line)] bg-paper text-[var(--ink)] hover:border-[var(--ink)] hover:bg-[var(--soft)]'
            }`}
          >
            音频对口型
          </button>

          <input
            ref={fileInputRef}
            type="file"
            accept="audio/*"
            className="hidden"
            onChange={(e) => {
              const file = e.currentTarget.files?.[0];
              if (file) {
                onLoadAudioFile(file);
              }
              e.currentTarget.value = '';
            }}
          />
        </div>

        {/* Active File Name */}
        {status.mode === 'file' && status.fileName && (
          <div
            className="mb-2 px-1.5 py-1 border border-[var(--line)] bg-[var(--soft)] text-[10px] text-[var(--grey)] truncate"
            title={status.fileName}
          >
            {status.fileName}
          </div>
        )}

        {/* Live 24-Bar Monochrome Waveform Strip */}
        <div
          aria-label="实时音频波形"
          className="relative h-7 px-1.5 py-[2px] mb-2 border border-[var(--line)] bg-[var(--soft)] flex items-center gap-[2px] overflow-hidden"
        >
          <div className="pointer-events-none absolute inset-x-0 top-1/2 -translate-y-1/2 h-[1px] bg-[var(--line)]" />
          {BAR_INDICES.map((index) => {
            let barStyle: { transform: string; backgroundColor: string } = IDLE_BAR_STYLE;
            if (waveformBars) {
              const raw = waveformBars[index] ?? 0;
              const level = Number.isFinite(raw) ? Math.max(0, Math.min(1, raw)) : 0;
              const scale = Math.max(MIN_BAR_SCALE, level);
              const hasSignal = level > 0.02;
              barStyle = {
                transform: `scaleY(${scale.toFixed(3)})`,
                backgroundColor: hasSignal ? '#000000' : 'var(--line-strong)',
              };
            }
            return (
              <div key={index} className="relative z-10 flex-1 h-full flex items-center justify-center">
                <div
                  ref={(el) => {
                    barElsRef.current[index] = el;
                  }}
                  className="w-full h-full origin-center will-change-transform"
                  style={barStyle}
                />
              </div>
            );
          })}
        </div>

        {/* Sensitivity Slider */}
        <div>
          <div className="flex items-baseline justify-between mb-0.5">
            <span className="text-[11px] text-[var(--grey)]">灵敏度</span>
            <span className="num text-[11px] text-[var(--ink)]">
              {status.sensitivity.toFixed(2)}×
            </span>
          </div>
          <SwissSlider
            value={status.sensitivity}
            min={0.4}
            max={2.5}
            step={0.05}
            onChange={onSensitivityChange}
            onDoubleClick={() => onSensitivityChange(1.0)}
          />
        </div>

        {/* Inline Error Message */}
        {status.error && (
          <div
            role="alert"
            className="mt-2 px-2 py-1.5 border border-[var(--ink)] bg-[var(--soft)] text-[11px] text-[var(--ink)] leading-snug"
          >
            {status.error}
          </div>
        )}
      </div>
    );
  }
);

export default LipSyncPanel;
