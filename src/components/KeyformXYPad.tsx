import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { ParamId } from '../types/live2d';

export interface KeyformXYPadProps {
  paramX: ParamId;
  paramY: ParamId;
  labelX: string;
  labelY: string;
  keysX: number[];
  keysY: number[];
  valueX: number;
  valueY: number;
  canSynthesize4Corners: boolean;
  onChangeXY: (x: number, y: number) => void;
  onSynthesize4Corners: () => void;
}

function findNeutralIndex(ticks: readonly number[]): number {
  for (let i = 0; i < ticks.length; i++) {
    if (Math.abs(ticks[i]) <= 1e-6) return i;
  }
  return Math.floor(ticks.length / 2);
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

export function KeyformXYPad({
  paramX,
  paramY,
  labelX,
  labelY,
  keysX,
  keysY,
  valueX,
  valueY,
  canSynthesize4Corners,
  onChangeXY,
  onSynthesize4Corners,
}: KeyformXYPadProps) {
  const padRef = useRef<HTMLDivElement | null>(null);
  const draggingRef = useRef(false);
  const toastTimerRef = useRef<number | null>(null);
  const [synthToast, setSynthToast] = useState(false);

  useEffect(() => {
    return () => {
      if (toastTimerRef.current !== null) {
        window.clearTimeout(toastTimerRef.current);
      }
    };
  }, []);

  const { minX, maxX, spanX, minY, maxY, spanY, centerXIdx, centerYIdx } = useMemo(() => {
    const loX = keysX.length > 0 ? Math.min(...keysX) : -1;
    const hiX = keysX.length > 0 ? Math.max(...keysX) : 1;
    const loY = keysY.length > 0 ? Math.min(...keysY) : -1;
    const hiY = keysY.length > 0 ? Math.max(...keysY) : 1;
    return {
      minX: loX,
      maxX: hiX,
      spanX: Math.max(1e-6, hiX - loX),
      minY: loY,
      maxY: hiY,
      spanY: Math.max(1e-6, hiY - loY),
      centerXIdx: findNeutralIndex(keysX),
      centerYIdx: findNeutralIndex(keysY),
    };
  }, [keysX, keysY]);

  const toPctX = useCallback(
    (x: number) => clamp(((x - minX) / spanX) * 100, 0, 100),
    [minX, spanX]
  );

  // Screen Y: max top -> min bottom so +AngleY points upward intuitively
  const toPctY = useCallback(
    (y: number) => clamp(((maxY - y) / spanY) * 100, 0, 100),
    [maxY, spanY]
  );

  const updateFromClientPoint = useCallback(
    (clientX: number, clientY: number) => {
      const el = padRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      const rx = clamp((clientX - rect.left) / Math.max(1, rect.width), 0, 1);
      const ry = clamp((clientY - rect.top) / Math.max(1, rect.height), 0, 1);
      const nextX = Number((minX + rx * spanX).toFixed(3));
      const nextY = Number((maxY - ry * spanY).toFixed(3));
      onChangeXY(clamp(nextX, minX, maxX), clamp(nextY, minY, maxY));
    },
    [minX, maxX, spanX, minY, maxY, spanY, onChangeXY]
  );

  const cursorPctX = toPctX(valueX);
  const cursorPctY = toPctY(valueY);
  const tolX = Math.max(1e-3, spanX * 0.025);
  const tolY = Math.max(1e-3, spanY * 0.025);

  const handleSynthesizeClick = () => {
    if (!canSynthesize4Corners) return;
    onSynthesize4Corners();
    setSynthToast(true);
    if (toastTimerRef.current !== null) {
      window.clearTimeout(toastTimerRef.current);
    }
    toastTimerRef.current = window.setTimeout(() => {
      setSynthToast(false);
      toastTimerRef.current = null;
    }, 2000);
  };

  return (
    <div className="border border-[var(--line)] bg-[var(--soft)]/40 p-2.5 space-y-2">
      {/* Header: Axis Labels + Numeric Readout */}
      <div className="flex items-baseline justify-between gap-2 text-[11px]">
        <span
          className="font-medium text-[var(--ink)] truncate"
          title={`${paramX} × ${paramY}`}
        >
          {labelX} × {labelY}
        </span>
        <span className="num text-[10px] text-[var(--grey)] shrink-0">
          ({valueX.toFixed(1)}, {valueY.toFixed(1)})
        </span>
      </div>

      {/* Square Monochrome 2D XY Grid Pad */}
      <div
        ref={padRef}
        role="application"
        aria-label={`2D 参数控制板 ${labelX} × ${labelY}`}
        onPointerDown={(e) => {
          draggingRef.current = true;
          e.currentTarget.setPointerCapture(e.pointerId);
          updateFromClientPoint(e.clientX, e.clientY);
        }}
        onPointerMove={(e) => {
          if (!draggingRef.current) return;
          updateFromClientPoint(e.clientX, e.clientY);
        }}
        onPointerUp={(e) => {
          if (!draggingRef.current) return;
          draggingRef.current = false;
          if (e.currentTarget.hasPointerCapture(e.pointerId)) {
            e.currentTarget.releasePointerCapture(e.pointerId);
          }
        }}
        onPointerCancel={(e) => {
          if (!draggingRef.current) return;
          draggingRef.current = false;
          if (e.currentTarget.hasPointerCapture(e.pointerId)) {
            e.currentTarget.releasePointerCapture(e.pointerId);
          }
        }}
        className="relative aspect-square w-full max-w-[180px] mx-auto border border-[var(--line)] bg-paper select-none touch-none cursor-crosshair"
      >
        {/* Vertical grid lines (keysX) */}
        {keysX.map((kx, ix) => {
          const leftPct = toPctX(kx);
          const isCenter = ix === centerXIdx;
          return (
            <div
              key={`vx-${ix}-${kx}`}
              style={{ left: `${leftPct}%` }}
              className={`pointer-events-none absolute top-0 bottom-0 w-[1px] -translate-x-1/2 ${
                isCenter ? 'bg-[var(--line-strong)]' : 'bg-[var(--line)]/75'
              }`}
            />
          );
        })}

        {/* Horizontal grid lines (keysY) */}
        {keysY.map((ky, iy) => {
          const topPct = toPctY(ky);
          const isCenter = iy === centerYIdx;
          return (
            <div
              key={`hy-${iy}-${ky}`}
              style={{ top: `${topPct}%` }}
              className={`pointer-events-none absolute left-0 right-0 h-[1px] -translate-y-1/2 ${
                isCenter ? 'bg-[var(--line-strong)]' : 'bg-[var(--line)]/75'
              }`}
            />
          );
        })}

        {/* Intersection keyform nodes */}
        {keysX.map((kx, ix) =>
          keysY.map((ky, iy) => {
            const leftPct = toPctX(kx);
            const topPct = toPctY(ky);
            const isCardinalOrCenter = ix === centerXIdx || iy === centerYIdx;
            const isActive =
              Math.abs(valueX - kx) <= tolX && Math.abs(valueY - ky) <= tolY;
            return (
              <button
                key={`node-${ix}-${iy}`}
                type="button"
                tabIndex={-1}
                title={`${labelX}=${kx}, ${labelY}=${ky}`}
                aria-label={`吸附到 (${kx}, ${ky})`}
                onPointerDown={(e) => {
                  e.stopPropagation();
                  onChangeXY(kx, ky);
                }}
                style={{ left: `${leftPct}%`, top: `${topPct}%` }}
                className={`absolute -translate-x-1/2 -translate-y-1/2 rotate-45 p-0 cursor-pointer transition-transform hover:scale-125 z-10 ${
                  isCardinalOrCenter ? 'w-2 h-2 border-[1.5px]' : 'w-1.5 h-1.5 border'
                } ${
                  isActive
                    ? 'bg-[#000000] border-[#000000]'
                    : isCardinalOrCenter
                      ? 'bg-paper border-[var(--ink)]'
                      : 'bg-paper border-[var(--grey)]'
                }`}
              />
            );
          })
        )}

        {/* Solid black 10x10px square live cursor */}
        <div
          style={{ left: `${cursorPctX}%`, top: `${cursorPctY}%` }}
          className="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2 w-2.5 h-2.5 bg-[#000000] border border-white z-20"
        />
      </div>

      {/* 4-Corner Auto-Synthesis Button */}
      <div className="space-y-1">
        <button
          type="button"
          disabled={!canSynthesize4Corners}
          onClick={handleSynthesizeClick}
          className={`w-full h-7 px-2 border text-[11px] transition-colors ${
            canSynthesize4Corners
              ? 'border-[var(--ink)] bg-paper text-[var(--ink)] hover:bg-[var(--ink)] hover:text-white cursor-pointer'
              : 'border-[var(--line)] bg-[var(--soft)] text-[var(--muted)] cursor-not-allowed'
          }`}
        >
          自动合成四隅（由上下左右生成四角）
        </button>

        {synthToast && (
          <div className="px-2 py-1 border border-[var(--ink)] bg-[var(--ink)] text-white text-[10px] text-center">
            已由上下左右关键帧合成四隅形态
          </div>
        )}
      </div>
    </div>
  );
}
