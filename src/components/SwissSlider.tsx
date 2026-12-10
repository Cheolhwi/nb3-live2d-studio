import { useCallback, useRef } from 'react';

interface SwissSliderProps {
  value: number;
  min: number;
  max: number;
  step?: number;
  disabled?: boolean;
  onChange: (value: number) => void;
  onDoubleClick?: () => void;
  onDragStart?: () => void;
  onDragEnd?: () => void;
}

/**
 * Pure-DOM square black Swiss slider.
 * Never falls back to native OS blue circular range thumbs on Safari/Chrome/Firefox.
 */
export function SwissSlider({
  value,
  min,
  max,
  step = 0.01,
  disabled = false,
  onChange,
  onDoubleClick,
  onDragStart,
  onDragEnd,
}: SwissSliderProps) {
  const trackRef = useRef<HTMLDivElement | null>(null);
  const draggingRef = useRef(false);

  const clampAndSnap = useCallback(
    (clientX: number) => {
      const el = trackRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
      const raw = min + ratio * (max - min);
      const snapped = Math.round(raw / step) * step;
      const clamped = Math.max(min, Math.min(max, Number(snapped.toFixed(6))));
      onChange(clamped);
    },
    [min, max, step, onChange]
  );

  const pct = Math.max(0, Math.min(100, ((value - min) / Math.max(1e-6, max - min)) * 100));
  const isBipolar = min < 0 && max > 0;
  const zeroPct = isBipolar ? ((0 - min) / (max - min)) * 100 : 0;
  const fillLeft = isBipolar ? Math.min(zeroPct, pct) : 0;
  const fillWidth = isBipolar ? Math.abs(pct - zeroPct) : pct;

  return (
    <div
      ref={trackRef}
      role="slider"
      tabIndex={disabled ? -1 : 0}
      aria-valuemin={min}
      aria-valuemax={max}
      aria-valuenow={value}
      aria-disabled={disabled}
      onDoubleClick={disabled ? undefined : onDoubleClick}
      onKeyDown={(e) => {
        if (disabled) return;
        const delta = e.shiftKey ? step * 5 : step;
        if (e.key === 'ArrowRight' || e.key === 'ArrowUp') {
          e.preventDefault();
          onChange(Math.min(max, Number((value + delta).toFixed(6))));
        } else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') {
          e.preventDefault();
          onChange(Math.max(min, Number((value - delta).toFixed(6))));
        }
      }}
      onPointerDown={(e) => {
        if (disabled) return;
        draggingRef.current = true;
        e.currentTarget.setPointerCapture(e.pointerId);
        onDragStart?.();
        clampAndSnap(e.clientX);
      }}
      onPointerMove={(e) => {
        if (disabled || !draggingRef.current) return;
        clampAndSnap(e.clientX);
      }}
      onPointerUp={(e) => {
        if (!draggingRef.current) return;
        draggingRef.current = false;
        if (e.currentTarget.hasPointerCapture(e.pointerId)) {
          e.currentTarget.releasePointerCapture(e.pointerId);
        }
        onDragEnd?.();
      }}
      onPointerCancel={(e) => {
        if (!draggingRef.current) return;
        draggingRef.current = false;
        if (e.currentTarget.hasPointerCapture(e.pointerId)) {
          e.currentTarget.releasePointerCapture(e.pointerId);
        }
        onDragEnd?.();
      }}
      className={`relative w-full h-6 flex items-center select-none touch-none ${
        disabled ? 'opacity-45 cursor-default' : 'cursor-pointer group'
      }`}
    >
      {/* 2px full track */}
      <div className="relative w-full h-[2px] bg-[var(--line)]">
        {/* Bipolar center zero tick */}
        {isBipolar && (
          <div
            className="absolute top-1/2 -translate-y-1/2 w-[1px] h-2 bg-[var(--line-strong)]"
            style={{ left: `${zeroPct}%` }}
          />
        )}
        {/* Active black filled segment */}
        <div
          className="absolute top-0 bottom-0 bg-[var(--ink)]"
          style={{ left: `${fillLeft}%`, width: `${fillWidth}%` }}
        />
      </div>

      {/* Crisp 12x12px solid black square thumb */}
      <div
        className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-3 h-3 bg-[#000000] transition-transform duration-150 group-hover:scale-110"
        style={{ left: `${pct}%` }}
      />
    </div>
  );
}
