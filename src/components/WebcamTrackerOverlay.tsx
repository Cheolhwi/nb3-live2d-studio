import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from 'react';
import type {
  WebcamDelegatePreference,
  WebcamFilterPreset,
  WebcamTrackerStatus,
} from '../engine/webcamFaceTracker';
import { SwissSlider } from './SwissSlider';

export interface WebcamTrackerOverlayHandle {
  updateTelemetry: (text: string) => void;
}

export interface WebcamTrackerOverlayProps {
  status: WebcamTrackerStatus;
  headOnly: boolean;
  suspendedReason?: string | null;
  onResumeFromSuspend?: () => void;
  onAttachVideo: (el: HTMLVideoElement | null) => void;
  onCalibrate: () => void;
  onToggleMirror: () => void;
  onToggleHeadOnly: () => void;
  onSelectDelegate: (pref: WebcamDelegatePreference) => void;
  onSelectFilterPreset: (preset: WebcamFilterPreset) => void;
  onSensitivityChange: (value: number) => void;
  onStop: () => void;
  onRetry: () => void;
}

const FILTER_PRESET_OPTIONS: ReadonlyArray<{ id: WebcamFilterPreset; label: string; title: string }> = [
  { id: 'low-latency', label: '极速', title: '最低相位滞后（高响应 OneEuroFilter）' },
  { id: 'balanced', label: '均衡', title: '延迟与防抖均衡' },
  { id: 'smooth', label: '顺滑', title: '弱光环境强防抖平滑' },
];

export const WebcamTrackerOverlay = forwardRef<
  WebcamTrackerOverlayHandle,
  WebcamTrackerOverlayProps
>(function WebcamTrackerOverlay(
  {
    status,
    headOnly,
    suspendedReason,
    onResumeFromSuspend,
    onAttachVideo,
    onCalibrate,
    onToggleMirror,
    onToggleHeadOnly,
    onSelectDelegate,
    onSelectFilterPreset,
    onSensitivityChange,
    onStop,
    onRetry,
  },
  ref
) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const telemetryRef = useRef<HTMLSpanElement | null>(null);
  const [showPreview, setShowPreview] = useState(true);
  const [calibToast, setCalibToast] = useState(false);

  useImperativeHandle(
    ref,
    () => ({
      updateTelemetry(text: string) {
        if (telemetryRef.current && telemetryRef.current.textContent !== text) {
          telemetryRef.current.textContent = text;
        }
      },
    }),
    []
  );

  useEffect(() => {
    if (showPreview && status.mode === 'running') {
      onAttachVideo(videoRef.current);
    } else {
      onAttachVideo(null);
    }
    return () => onAttachVideo(null);
  }, [showPreview, status.mode, onAttachVideo]);

  const handleCalibrate = () => {
    onCalibrate();
    setCalibToast(true);
    window.setTimeout(() => setCalibToast(false), 1400);
  };

  const telemetryLabel =
    status.mode === 'loading'
      ? `加载 ${status.preferredDelegate} 模型...`
      : status.switchingBackend
        ? `切换 ${status.preferredDelegate}...`
        : status.mode === 'error'
          ? '异常'
          : status.faceDetected
            ? `${status.delegate ?? status.preferredDelegate} · ${status.inferMs.toFixed(1)}ms · 相机${Math.round(status.fps)}fps`
            : '等待人脸入镜';

  return (
    <div className="absolute left-5 bottom-16 z-20 w-[224px] border border-[var(--ink)] bg-paper/95 backdrop-blur-sm p-2.5 space-y-2 shadow-[0_6px_24px_rgba(0,0,0,0.08)]">
      {/* Header */}
      <div className="flex items-center justify-between gap-1.5">
        <div className="flex items-center gap-1.5 min-w-0">
          <span
            className={`w-1.5 h-1.5 shrink-0 ${
              status.mode === 'running' && status.faceDetected
                ? 'bg-[var(--ink)]'
                : status.mode === 'error'
                  ? 'bg-red-600'
                  : 'bg-[var(--muted)]'
            }`}
          />
          <span className="text-[11px] font-medium text-[var(--ink)] truncate">摄像头面捕</span>
        </div>
        <button
          type="button"
          onClick={onStop}
          className="h-5 px-1.5 border border-[var(--line)] hover:border-[var(--ink)] bg-paper text-[10px] text-[var(--grey)] hover:text-[var(--ink)] cursor-pointer transition-colors"
        >
          关闭
        </button>
      </div>

      {/* Live Telemetry */}
      <div className="flex items-center justify-between gap-1 text-[10px] num text-[var(--grey)] border-y border-[var(--line)] py-1">
        <span ref={telemetryRef} className="truncate">
          {telemetryLabel}
        </span>
        {status.mode === 'running' && (
          <button
            type="button"
            onClick={() => setShowPreview((v) => !v)}
            className="shrink-0 text-[10px] text-[var(--grey)] hover:text-[var(--ink)] underline underline-offset-2 cursor-pointer"
          >
            {showPreview ? '隐藏' : '预览'}
          </button>
        )}
      </div>

      {/* Compact Mirrored Video Preview */}
      {status.mode === 'running' && showPreview && (
        <div className="relative w-full aspect-[4/3] bg-[#111111] border border-[var(--line)] overflow-hidden">
          <video
            ref={videoRef}
            muted
            playsInline
            className="w-full h-full object-cover"
            style={{ transform: status.mirrored ? 'scaleX(-1)' : undefined }}
          />
          {!status.faceDetected && (
            <div className="absolute inset-0 flex items-center justify-center bg-black/45 text-white text-[10px]">
              请正对摄像头
            </div>
          )}
          {calibToast && (
            <div className="absolute inset-x-1.5 bottom-1.5 px-1.5 py-0.5 bg-[var(--ink)] text-white text-[10px] text-center">
              已校准居中
            </div>
          )}
        </div>
      )}

      {/* Error State */}
      {status.mode === 'error' && status.error && (
        <div className="space-y-1.5">
          <div className="text-[10px] leading-snug text-red-700 bg-red-50 border border-red-200 px-2 py-1.5">
            {status.error}
          </div>
          <button
            type="button"
            onClick={onRetry}
            className="w-full h-6 border border-[var(--ink)] bg-[var(--ink)] text-white text-[10px] cursor-pointer hover:opacity-85 transition-opacity"
          >
            重试连接摄像头
          </button>
        </div>
      )}

      {/* Controls */}
      {status.mode === 'running' && (
        <>
          {suspendedReason && (
            <div className="flex items-center justify-between gap-1.5 px-2 py-1 border border-[var(--ink)] bg-[var(--soft)] text-[10px] text-[var(--ink)]">
              <span className="truncate">{suspendedReason} · 面捕已暂停</span>
              {onResumeFromSuspend && (
                <button
                  type="button"
                  onClick={onResumeFromSuspend}
                  className="shrink-0 underline underline-offset-2 text-[var(--ink)] hover:opacity-70 cursor-pointer"
                >
                  恢复
                </button>
              )}
            </div>
          )}

          <div className="grid grid-cols-3 gap-1">
            <button
              type="button"
              onClick={handleCalibrate}
              disabled={!status.faceDetected}
              className={`h-6 px-1 border text-[10px] transition-colors ${
                status.faceDetected
                  ? 'border-[var(--ink)] bg-paper text-[var(--ink)] hover:bg-[var(--ink)] hover:text-white cursor-pointer'
                  : 'border-[var(--line)] bg-[var(--soft)] text-[var(--muted)] cursor-not-allowed'
              }`}
            >
              校准
            </button>
            <button
              type="button"
              onClick={onToggleMirror}
              aria-pressed={status.mirrored}
              className={`h-6 px-1 border text-[10px] cursor-pointer transition-colors ${
                status.mirrored
                  ? 'border-[var(--ink)] bg-[var(--ink)] text-white'
                  : 'border-[var(--line)] bg-paper text-[var(--grey)] hover:border-[var(--ink)] hover:text-[var(--ink)]'
              }`}
            >
              镜像
            </button>
            <button
              type="button"
              onClick={onToggleHeadOnly}
              aria-pressed={headOnly}
              title="开启后仅追踪头部与身体转角，忽略摄像头表情"
              className={`h-6 px-1 border text-[10px] cursor-pointer transition-colors ${
                headOnly
                  ? 'border-[var(--ink)] bg-[var(--ink)] text-white'
                  : 'border-[var(--line)] bg-paper text-[var(--grey)] hover:border-[var(--ink)] hover:text-[var(--ink)]'
              }`}
            >
              {headOnly ? '仅头部' : '全表情'}
            </button>
          </div>

          <div className="space-y-1">
            <div className="flex items-center justify-between text-[10px] text-[var(--grey)]">
              <span>推理后端</span>
              <span className="num text-[9px] text-[var(--muted)]">
                {status.deliveryMode}
                {status.bitmapSize ? ` · ${status.bitmapSize}` : ''}
              </span>
            </div>
            <div className="grid grid-cols-2 gap-1">
              {(
                [
                  { id: 'GPU', label: 'GPU WebGL2' },
                  { id: 'CPU', label: 'CPU SIMD' },
                ] as const
              ).map((opt) => {
                const active = (status.delegate ?? status.preferredDelegate) === opt.id;
                return (
                  <button
                    key={opt.id}
                    type="button"
                    disabled={status.switchingBackend}
                    onClick={() => onSelectDelegate(opt.id)}
                    aria-pressed={active}
                    className={`h-6 px-1 border text-[10px] transition-colors ${
                      status.switchingBackend
                        ? 'border-[var(--line)] bg-[var(--soft)] text-[var(--muted)] cursor-wait'
                        : active
                          ? 'border-[var(--ink)] bg-[var(--ink)] text-white cursor-pointer'
                          : 'border-[var(--line)] bg-paper text-[var(--grey)] hover:border-[var(--ink)] hover:text-[var(--ink)] cursor-pointer'
                    }`}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="space-y-1">
            <div className="flex items-center justify-between text-[10px] text-[var(--grey)]">
              <span>滤波档位</span>
              <span className="text-[9px] text-[var(--muted)]">
                {status.filterPreset === 'low-latency'
                  ? '最低滞后'
                  : status.filterPreset === 'balanced'
                    ? '默认均衡'
                    : '弱光防抖'}
              </span>
            </div>
            <div className="grid grid-cols-3 gap-1">
              {FILTER_PRESET_OPTIONS.map((opt) => {
                const active = status.filterPreset === opt.id;
                return (
                  <button
                    key={opt.id}
                    type="button"
                    title={opt.title}
                    onClick={() => onSelectFilterPreset(opt.id)}
                    aria-pressed={active}
                    className={`h-6 px-1 border text-[10px] cursor-pointer transition-colors ${
                      active
                        ? 'border-[var(--ink)] bg-[var(--ink)] text-white'
                        : 'border-[var(--line)] bg-paper text-[var(--grey)] hover:border-[var(--ink)] hover:text-[var(--ink)]'
                    }`}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="space-y-0.5">
            <div className="flex items-center justify-between text-[10px] text-[var(--grey)]">
              <span>追踪灵敏度</span>
              <span className="num text-[var(--ink)]">{status.sensitivity.toFixed(2)}×</span>
            </div>
            <SwissSlider
              value={status.sensitivity}
              min={0.5}
              max={2.0}
              step={0.05}
              onChange={onSensitivityChange}
              onDoubleClick={() => onSensitivityChange(1.15)}
            />
          </div>
        </>
      )}
    </div>
  );
});

WebcamTrackerOverlay.displayName = 'WebcamTrackerOverlay';
