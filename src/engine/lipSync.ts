export type LipSyncMode = 'idle' | 'mic' | 'file' | 'error';

export type LipSyncVowel = 'REST' | 'A' | 'I' | 'U' | 'E' | 'O';

export interface LipSyncFrameOutput {
  openY: number;
  form: number;
  funnel: number;
  pucker: number;
  level: number;
  vowel: LipSyncVowel;
  waveformBars: number[];
}

export interface LipSyncFastOutput {
  openY: number;
  form: number;
  funnel: number;
  pucker: number;
  level: number;
  vowel: LipSyncVowel;
  waveformBars: Float32Array;
}

export interface LipSyncSmoothingState {
  openY: number;
  form: number;
  funnel: number;
  pucker: number;
  level: number;
}

export interface LipSyncStatus {
  mode: LipSyncMode;
  active: boolean;
  fileName: string | null;
  isPaused: boolean;
  error: string | null;
  sensitivity: number;
}

export interface BandBinRanges {
  lowStart: number;
  lowEnd: number;
  midEnd: number;
  highEnd: number;
}

const DEFAULT_BAR_COUNT = 24;
const FFT_SIZE = 512;
const NOISE_GATE_RMS = 0.012;
const SILENCE_OPEN_THRESHOLD = 0.06;
const SENSITIVITY_MIN = 0.3;
const SENSITIVITY_MAX = 3.0;

const REST_FORM = 0.25;
const ATTACK_ALPHA = 0.55;
const RELEASE_ALPHA = 0.26;
const SHAPE_ATTACK_ALPHA = 0.55;
const SHAPE_RELEASE_ALPHA = 0.3;
const ZERO_SNAP_EPSILON = 1e-4;

const LOW_BAND_MIN_HZ = 150;
const LOW_BAND_MAX_HZ = 650;
const MID_BAND_MAX_HZ = 1800;
const HIGH_BAND_MAX_HZ = 4200;

const EMPTY_TIME_DOMAIN = new Float32Array(0);
const EMPTY_BAND_RANGES: BandBinRanges = { lowStart: 0, lowEnd: 0, midEnd: 0, highEnd: 0 };

let cachedBandBinCount = -1;
let cachedBandSampleRate = -1;
let cachedBandRanges: BandBinRanges = EMPTY_BAND_RANGES;

// Module-level unboxed float64 scratch registers: [0] = rms, [1] = clampedSensitivity.
// Prevents V8 HeapNumber boxing across internal helper boundaries.
const scratchFloats = new Float64Array(2);

let scratchFastOutput: LipSyncFastOutput = {
  openY: 0,
  form: REST_FORM,
  funnel: 0,
  pucker: 0,
  level: 0,
  vowel: 'REST',
  waveformBars: new Float32Array(DEFAULT_BAR_COUNT),
};

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  if (value < min) return min;
  if (value > max) return max;
  return value;
}

export function createInitialLipSyncSmoothingState(): LipSyncSmoothingState {
  return {
    openY: 0,
    form: REST_FORM,
    funnel: 0,
    pucker: 0,
    level: 0,
  };
}

function smoothScalar(current: number, target: number, attack: number, release: number): number {
  const alpha = target > current ? attack : release;
  const next = current + (target - current) * alpha;
  if (target === 0 && Math.abs(next) < ZERO_SNAP_EPSILON) {
    return 0;
  }
  return next;
}

function smoothSignedForm(current: number, target: number): number {
  const movingAwayFromRest = Math.abs(target - REST_FORM) > Math.abs(current - REST_FORM);
  const alpha = movingAwayFromRest ? SHAPE_ATTACK_ALPHA : SHAPE_RELEASE_ALPHA;
  const next = current + (target - current) * alpha;
  if (target === REST_FORM && Math.abs(next - REST_FORM) < ZERO_SNAP_EPSILON) {
    return REST_FORM;
  }
  return next;
}

/**
 * Precomputes integer FFT bin ranges `[lowStart, lowEnd)`, `[lowEnd, midEnd)`,
 * `[midEnd, highEnd)` matching the formant frequency bands (150–650–1800–4200 Hz).
 */
export function computeBandBinRanges(binCount: number, sampleRate: number): BandBinRanges {
  if (binCount <= 0 || !Number.isFinite(sampleRate) || sampleRate <= 0) {
    return { lowStart: 0, lowEnd: 0, midEnd: 0, highEnd: 0 };
  }

  const hzPerBin = (sampleRate * 0.5) / binCount;

  let lowStart = Math.max(0, Math.min(binCount, Math.ceil(LOW_BAND_MIN_HZ / hzPerBin)));
  while (lowStart > 0 && (lowStart - 1) * hzPerBin >= LOW_BAND_MIN_HZ) lowStart--;
  while (lowStart < binCount && lowStart * hzPerBin < LOW_BAND_MIN_HZ) lowStart++;

  let highEnd = Math.max(lowStart, Math.min(binCount, Math.floor(HIGH_BAND_MAX_HZ / hzPerBin) + 1));
  while (highEnd > lowStart && (highEnd - 1) * hzPerBin > HIGH_BAND_MAX_HZ) highEnd--;
  while (highEnd < binCount && highEnd * hzPerBin <= HIGH_BAND_MAX_HZ) highEnd++;

  let lowEnd = Math.max(lowStart, Math.min(highEnd, Math.ceil(LOW_BAND_MAX_HZ / hzPerBin)));
  while (lowEnd > lowStart && (lowEnd - 1) * hzPerBin >= LOW_BAND_MAX_HZ) lowEnd--;
  while (lowEnd < highEnd && lowEnd * hzPerBin < LOW_BAND_MAX_HZ) lowEnd++;

  let midEnd = Math.max(lowEnd, Math.min(highEnd, Math.ceil(MID_BAND_MAX_HZ / hzPerBin)));
  while (midEnd > lowEnd && (midEnd - 1) * hzPerBin >= MID_BAND_MAX_HZ) midEnd--;
  while (midEnd < highEnd && midEnd * hzPerBin < MID_BAND_MAX_HZ) midEnd++;

  return { lowStart, lowEnd, midEnd, highEnd };
}

function getCachedBandBinRanges(binCount: number, sampleRate: number): BandBinRanges {
  if (binCount === cachedBandBinCount && sampleRate === cachedBandSampleRate) {
    return cachedBandRanges;
  }
  const ranges = computeBandBinRanges(binCount, sampleRate);
  cachedBandBinCount = binCount;
  cachedBandSampleRate = sampleRate;
  cachedBandRanges = ranges;
  return ranges;
}

/**
 * Scans timeDomain in a single pass for RMS + per-bar peaks into `bars`.
 * Stores `rms` in `scratchFloats[0]` and returns `true` when `rms >= NOISE_GATE_RMS`.
 * Reads `clampedSensitivity` from `scratchFloats[1]` to avoid float64 boxing across call boundaries.
 */
function scanTimeDomainIntoBars(timeDomain: Float32Array, bars: Float32Array): boolean {
  const len = timeDomain.length;
  const barCount = bars.length;
  if (len === 0) {
    if (barCount > 0) bars.fill(0);
    scratchFloats[0] = 0;
    return false;
  }

  let sumSq = 0;
  const gain = Math.min(2.4, 0.9 + 0.75 * scratchFloats[1]);

  if (barCount > 0 && len >= barCount) {
    let start = 0;
    for (let b = 0; b < barCount; b++) {
      const end = b === barCount - 1 ? len : Math.floor(((b + 1) * len) / barCount);
      let peak = 0;
      for (let i = start; i < end; i++) {
        const s = timeDomain[i];
        sumSq += s * s;
        const abs = s < 0 ? -s : s;
        if (abs > peak) peak = abs;
      }
      const scaled = peak * gain;
      bars[b] = scaled > 1 ? 1 : scaled;
      start = end;
    }

    if (!(sumSq < Infinity)) {
      sumSq = 0;
      start = 0;
      for (let b = 0; b < barCount; b++) {
        const end = b === barCount - 1 ? len : Math.floor(((b + 1) * len) / barCount);
        let peak = 0;
        for (let i = start; i < end; i++) {
          const s = timeDomain[i];
          if (!Number.isFinite(s)) continue;
          sumSq += s * s;
          const abs = s < 0 ? -s : s;
          if (abs > peak) peak = abs;
        }
        const scaled = peak * gain;
        bars[b] = scaled > 1 ? 1 : scaled;
        start = end;
      }
    }

    const rms = Math.sqrt(sumSq / len);
    scratchFloats[0] = rms;
    if (rms < NOISE_GATE_RMS) {
      bars.fill(0);
      return false;
    }
    return true;
  }

  for (let i = 0; i < len; i++) {
    const s = timeDomain[i];
    const abs = s < 0 ? -s : s;
    if (!(abs < Infinity)) continue;
    sumSq += s * s;
  }

  const rms = Math.sqrt(sumSq / len);
  scratchFloats[0] = rms;
  if (rms < NOISE_GATE_RMS) {
    if (barCount > 0) bars.fill(0);
    return false;
  }
  if (barCount > 0) {
    for (let b = 0; b < barCount; b++) {
      const start = Math.floor((b * len) / barCount);
      const end = Math.min(len, Math.max(start + 1, Math.floor(((b + 1) * len) / barCount)));
      let peak = 0;
      for (let i = start; i < end; i++) {
        const s = timeDomain[i];
        const abs = s < 0 ? -s : s;
        if (!(abs < Infinity)) continue;
        if (abs > peak) peak = abs;
      }
      const scaled = peak * gain;
      bars[b] = scaled > 1 ? 1 : scaled;
    }
  }
  return true;
}

function finishAudioFrameInPlace(
  freqBins: Uint8Array | null,
  bandRanges: BandBinRanges | null,
  sampleRate: number,
  state: LipSyncSmoothingState,
  out: LipSyncFastOutput
): void {
  const rms = scratchFloats[0];
  const clampedSensitivity = scratchFloats[1];

  const prevOpenY = clamp(state.openY, 0, 1);
  const prevForm = clamp(state.form, -1, 1);
  const prevFunnel = clamp(state.funnel, 0, 1);
  const prevPucker = clamp(state.pucker, 0, 1);
  const prevLevel = clamp(state.level, 0, 1);

  let targetOpen = 0;
  let targetLevel = 0;
  if (rms >= NOISE_GATE_RMS) {
    const gated = rms - NOISE_GATE_RMS;
    const drive = gated * 4.5 * clampedSensitivity;
    targetOpen = clamp(Math.pow(Math.max(0, drive), 0.82), 0, 1);
    targetLevel = clamp(drive, 0, 1);
  }

  let vowel: LipSyncVowel = 'REST';
  let targetForm = REST_FORM;
  let targetFunnel = 0;
  let targetPucker = 0;

  if (targetOpen >= SILENCE_OPEN_THRESHOLD) {
    let lowRatio = 0;
    let midRatio = 0;
    let highRatio = 0;

    if (freqBins !== null && freqBins.length > 0) {
      const ranges = bandRanges ?? getCachedBandBinRanges(freqBins.length, sampleRate);
      let lowEnergy = 0;
      let midEnergy = 0;
      let highEnergy = 0;

      for (let i = ranges.lowStart; i < ranges.lowEnd; i++) {
        const v = freqBins[i];
        lowEnergy += v * v;
      }
      for (let i = ranges.lowEnd; i < ranges.midEnd; i++) {
        const v = freqBins[i];
        midEnergy += v * v;
      }
      for (let i = ranges.midEnd; i < ranges.highEnd; i++) {
        const v = freqBins[i];
        highEnergy += v * v;
      }

      const totalEnergy = lowEnergy + midEnergy + highEnergy;
      if (totalEnergy > 0) {
        const invTotal = 1 / totalEnergy;
        lowRatio = lowEnergy * invTotal;
        midRatio = midEnergy * invTotal;
        highRatio = highEnergy * invTotal;
      }
    }

    if (highRatio > 0.34) {
      vowel = 'I';
      targetForm = 0.85;
      targetFunnel = 0;
      targetPucker = 0;
    } else if (lowRatio > 0.56 && highRatio < 0.16) {
      if (targetOpen >= 0.45) {
        vowel = 'O';
        targetForm = -0.3;
        targetFunnel = 0.85;
        targetPucker = 0.35;
      } else {
        vowel = 'U';
        targetForm = -0.35;
        targetFunnel = 0.45;
        targetPucker = 0.85;
      }
    } else if (highRatio >= 0.18 && midRatio >= 0.25) {
      vowel = 'E';
      targetForm = 0.58;
      targetFunnel = 0.05;
      targetPucker = 0;
    } else {
      vowel = 'A';
      targetForm = 0.42;
      targetFunnel = 0.12;
      targetPucker = 0;
    }
  }

  const openY = clamp(smoothScalar(prevOpenY, targetOpen, ATTACK_ALPHA, RELEASE_ALPHA), 0, 1);
  const level = clamp(smoothScalar(prevLevel, targetLevel, ATTACK_ALPHA, RELEASE_ALPHA), 0, 1);
  const form = clamp(smoothSignedForm(prevForm, targetForm), -1, 1);
  const funnel = clamp(
    smoothScalar(prevFunnel, targetFunnel, SHAPE_ATTACK_ALPHA, SHAPE_RELEASE_ALPHA),
    0,
    1
  );
  const pucker = clamp(
    smoothScalar(prevPucker, targetPucker, SHAPE_ATTACK_ALPHA, SHAPE_RELEASE_ALPHA),
    0,
    1
  );

  state.openY = openY;
  state.form = form;
  state.funnel = funnel;
  state.pucker = pucker;
  state.level = level;

  out.openY = openY;
  out.form = form;
  out.funnel = funnel;
  out.pucker = pucker;
  out.level = level;
  out.vowel = vowel;
}

/**
 * Zero-allocation in-place audio frame analyzer for real-time 60fps Live2D lip sync.
 * Mutates `state`, `out`, and `out.waveformBars` directly without heap allocations.
 */
export function analyzeAudioFrameInPlace(
  timeDomain: Float32Array,
  freqBins: Uint8Array | null,
  sampleRate: number,
  state: LipSyncSmoothingState,
  out: LipSyncFastOutput,
  sensitivity = 1.0
): void {
  scratchFloats[1] = Number.isFinite(sensitivity)
    ? clamp(sensitivity, SENSITIVITY_MIN, SENSITIVITY_MAX)
    : 1.0;

  const aboveGate = scanTimeDomainIntoBars(timeDomain, out.waveformBars);
  finishAudioFrameInPlace(
    aboveGate ? freqBins : null,
    null,
    sampleRate,
    state,
    out
  );
}

/**
 * Pure, deterministic audio frame analyzer for real-time Live2D lip sync.
 * Converts time-domain samples and FFT magnitude bins into smoothed mouth parameters,
 * vowel classification, and normalized waveform visualizer bars.
 */
export function analyzeAudioFrame(
  timeDomain: Float32Array,
  freqBins: Uint8Array,
  sampleRate: number,
  prev: LipSyncSmoothingState,
  sensitivity = 1.0,
  barCount = DEFAULT_BAR_COUNT
): { output: LipSyncFrameOutput; nextState: LipSyncSmoothingState } {
  const safeBarCount = Math.max(
    1,
    Math.floor(Number.isFinite(barCount) ? barCount : DEFAULT_BAR_COUNT)
  );
  if (scratchFastOutput.waveformBars.length !== safeBarCount) {
    scratchFastOutput.waveformBars = new Float32Array(safeBarCount);
  }

  const nextState: LipSyncSmoothingState = {
    openY: prev.openY,
    form: prev.form,
    funnel: prev.funnel,
    pucker: prev.pucker,
    level: prev.level,
  };

  analyzeAudioFrameInPlace(
    timeDomain,
    freqBins,
    sampleRate,
    nextState,
    scratchFastOutput,
    sensitivity
  );

  const srcBars = scratchFastOutput.waveformBars;
  const waveformBars = new Array<number>(safeBarCount);
  for (let i = 0; i < safeBarCount; i++) {
    waveformBars[i] = srcBars[i];
  }

  return {
    output: {
      openY: scratchFastOutput.openY,
      form: scratchFastOutput.form,
      funnel: scratchFastOutput.funnel,
      pucker: scratchFastOutput.pucker,
      level: scratchFastOutput.level,
      vowel: scratchFastOutput.vowel,
      waveformBars,
    },
    nextState,
  };
}

function formatMicrophoneError(err: unknown): string {
  const name = err instanceof Error ? err.name : '';
  if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
    return '麦克风权限被拒绝，请在浏览器地址栏允许麦克风访问';
  }
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
    return '未检测到可用的麦克风设备';
  }
  if (name === 'NotReadableError' || name === 'TrackStartError') {
    return '麦克风正被其他应用占用，无法读取音频流';
  }
  if (name === 'SecurityError') {
    return '麦克风访问需要在 HTTPS 或 localhost 安全环境下运行';
  }
  const msg = err instanceof Error && err.message ? err.message : String(err);
  return `无法启动麦克风：${msg}`;
}

function getAudioContextCtor(): typeof AudioContext | null {
  if (typeof globalThis === 'undefined') return null;
  const g = globalThis as typeof globalThis & {
    webkitAudioContext?: typeof AudioContext;
  };
  return g.AudioContext ?? g.webkitAudioContext ?? null;
}

export class Live2DLipSyncEngine {
  private audioCtx: AudioContext | null = null;
  private analyser: AnalyserNode | null = null;
  private sourceNode: AudioNode | null = null;
  private mediaStream: MediaStream | null = null;
  private audioEl: HTMLAudioElement | null = null;
  private objectUrl: string | null = null;
  private timeDomainBuffer: Float32Array<ArrayBuffer> | null = null;
  private freqBinsBuffer: Uint8Array<ArrayBuffer> | null = null;
  private bandRanges: BandBinRanges | null = null;
  private smoothingState: LipSyncSmoothingState = createInitialLipSyncSmoothingState();
  private readonly fastOutput: LipSyncFastOutput;
  private sensitivity = 1.0;
  private readonly barCount: number;
  private sessionToken = 0;

  private statusSnapshot: Readonly<LipSyncStatus> = Object.freeze({
    mode: 'idle',
    active: false,
    fileName: null,
    isPaused: false,
    error: null,
    sensitivity: 1.0,
  });

  constructor(barCount = DEFAULT_BAR_COUNT) {
    this.barCount = Math.max(
      1,
      Math.floor(Number.isFinite(barCount) ? barCount : DEFAULT_BAR_COUNT)
    );
    this.fastOutput = {
      openY: 0,
      form: REST_FORM,
      funnel: 0,
      pucker: 0,
      level: 0,
      vowel: 'REST',
      waveformBars: new Float32Array(this.barCount),
    };
  }

  private setStatus(next: LipSyncStatus): void {
    this.statusSnapshot = Object.freeze(next);
  }

  private resetOutputState(): void {
    this.smoothingState.openY = 0;
    this.smoothingState.form = REST_FORM;
    this.smoothingState.funnel = 0;
    this.smoothingState.pucker = 0;
    this.smoothingState.level = 0;
    this.fastOutput.openY = 0;
    this.fastOutput.form = REST_FORM;
    this.fastOutput.funnel = 0;
    this.fastOutput.pucker = 0;
    this.fastOutput.level = 0;
    this.fastOutput.vowel = 'REST';
    this.fastOutput.waveformBars.fill(0);
  }

  getStatusSnapshot(): Readonly<LipSyncStatus> {
    return this.statusSnapshot;
  }

  getStatus(): LipSyncStatus {
    return { ...this.statusSnapshot };
  }

  setSensitivity(v: number): void {
    if (!Number.isFinite(v)) return;
    const clamped = clamp(v, SENSITIVITY_MIN, SENSITIVITY_MAX);
    if (clamped === this.sensitivity) return;
    this.sensitivity = clamped;
    this.setStatus({
      ...this.statusSnapshot,
      sensitivity: this.sensitivity,
    });
  }

  private async ensureAudioContext(): Promise<AudioContext> {
    if (!this.audioCtx || this.audioCtx.state === 'closed') {
      const AudioCtxCtor = getAudioContextCtor();
      if (!AudioCtxCtor) {
        throw new Error('当前浏览器不支持 Web Audio API');
      }
      this.audioCtx = new AudioCtxCtor();
    }
    if (this.audioCtx.state === 'suspended') {
      await this.audioCtx.resume();
    }
    return this.audioCtx;
  }

  private setupAnalyser(ctx: AudioContext): AnalyserNode {
    const analyser = ctx.createAnalyser();
    analyser.fftSize = FFT_SIZE;
    analyser.smoothingTimeConstant = 0.25;
    this.analyser = analyser;
    this.timeDomainBuffer = new Float32Array(new ArrayBuffer(analyser.fftSize * 4));
    this.freqBinsBuffer = new Uint8Array(new ArrayBuffer(analyser.frequencyBinCount));
    this.bandRanges = computeBandBinRanges(analyser.frequencyBinCount, ctx.sampleRate);
    return analyser;
  }

  private cleanupActiveSource(): void {
    if (this.sourceNode) {
      try {
        this.sourceNode.disconnect();
      } catch {
        // Ignore already-disconnected audio node errors.
      }
      this.sourceNode = null;
    }

    if (this.analyser) {
      try {
        this.analyser.disconnect();
      } catch {
        // Ignore already-disconnected analyser errors.
      }
      this.analyser = null;
    }

    if (this.mediaStream) {
      for (const track of this.mediaStream.getTracks()) {
        track.onended = null;
        try {
          track.stop();
        } catch {
          // Ignore track stop errors.
        }
      }
      this.mediaStream = null;
    }

    if (this.audioEl) {
      this.audioEl.onended = null;
      this.audioEl.onerror = null;
      try {
        this.audioEl.pause();
        this.audioEl.removeAttribute('src');
        this.audioEl.load();
      } catch {
        // Ignore media element teardown errors.
      }
      this.audioEl = null;
    }

    if (this.objectUrl) {
      try {
        URL.revokeObjectURL(this.objectUrl);
      } catch {
        // Ignore object URL revoke errors.
      }
      this.objectUrl = null;
    }

    this.timeDomainBuffer = null;
    this.freqBinsBuffer = null;
    this.bandRanges = null;
  }

  async startMicrophone(): Promise<LipSyncStatus> {
    this.stop();
    const token = ++this.sessionToken;

    if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
      this.setStatus({
        mode: 'error',
        active: false,
        fileName: null,
        isPaused: false,
        error: '当前浏览器环境不支持麦克风访问（需要 HTTPS 或 localhost）',
        sensitivity: this.sensitivity,
      });
      return this.getStatus();
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (token !== this.sessionToken) {
        for (const track of stream.getTracks()) {
          track.stop();
        }
        return this.getStatus();
      }

      const ctx = await this.ensureAudioContext();
      if (token !== this.sessionToken) {
        for (const track of stream.getTracks()) {
          track.stop();
        }
        return this.getStatus();
      }

      const analyser = this.setupAnalyser(ctx);
      const source = ctx.createMediaStreamSource(stream);
      source.connect(analyser);

      this.mediaStream = stream;
      this.sourceNode = source;

      for (const track of stream.getTracks()) {
        track.onended = () => {
          if (token === this.sessionToken && this.statusSnapshot.mode === 'mic') {
            this.stop();
          }
        };
      }

      this.setStatus({
        mode: 'mic',
        active: true,
        fileName: null,
        isPaused: false,
        error: null,
        sensitivity: this.sensitivity,
      });
      return this.getStatus();
    } catch (err) {
      if (token !== this.sessionToken) {
        return this.getStatus();
      }
      this.cleanupActiveSource();
      this.setStatus({
        mode: 'error',
        active: false,
        fileName: null,
        isPaused: false,
        error: formatMicrophoneError(err),
        sensitivity: this.sensitivity,
      });
      return this.getStatus();
    }
  }

  async startAudioFile(file: File): Promise<LipSyncStatus> {
    this.stop();
    const token = ++this.sessionToken;

    if (typeof Audio === 'undefined' || typeof URL === 'undefined' || !URL.createObjectURL) {
      this.setStatus({
        mode: 'error',
        active: false,
        fileName: null,
        isPaused: false,
        error: '当前环境不支持音频文件播放',
        sensitivity: this.sensitivity,
      });
      return this.getStatus();
    }

    let createdUrl: string | null = null;
    let audioEl: HTMLAudioElement | null = null;

    try {
      const ctx = await this.ensureAudioContext();
      if (token !== this.sessionToken) {
        return this.getStatus();
      }

      createdUrl = URL.createObjectURL(file);
      audioEl = new Audio();
      audioEl.src = createdUrl;
      audioEl.preload = 'auto';
      audioEl.crossOrigin = 'anonymous';

      const analyser = this.setupAnalyser(ctx);
      const source = ctx.createMediaElementSource(audioEl);
      source.connect(analyser);
      analyser.connect(ctx.destination);

      this.objectUrl = createdUrl;
      this.audioEl = audioEl;
      this.sourceNode = source;

      audioEl.onended = () => {
        if (token === this.sessionToken && this.statusSnapshot.mode === 'file') {
          this.stop();
        }
      };

      audioEl.onerror = () => {
        if (token !== this.sessionToken) return;
        this.cleanupActiveSource();
        this.resetOutputState();
        this.setStatus({
          mode: 'error',
          active: false,
          fileName: null,
          isPaused: false,
          error: '音频文件解码失败，请尝试常见格式（MP3 / WAV / OGG / M4A）',
          sensitivity: this.sensitivity,
        });
      };

      await audioEl.play();
      if (token !== this.sessionToken) {
        this.cleanupActiveSource();
        return this.getStatus();
      }

      this.setStatus({
        mode: 'file',
        active: true,
        fileName: file.name || '音频文件',
        isPaused: false,
        error: null,
        sensitivity: this.sensitivity,
      });
      return this.getStatus();
    } catch (err) {
      if (token !== this.sessionToken) {
        if (audioEl) {
          audioEl.pause();
        }
        if (createdUrl && createdUrl !== this.objectUrl) {
          URL.revokeObjectURL(createdUrl);
        }
        return this.getStatus();
      }
      this.cleanupActiveSource();
      const msg = err instanceof Error && err.message ? err.message : String(err);
      this.setStatus({
        mode: 'error',
        active: false,
        fileName: null,
        isPaused: false,
        error: `无法播放音频文件：${msg}`,
        sensitivity: this.sensitivity,
      });
      return this.getStatus();
    }
  }

  togglePauseFile(): LipSyncStatus {
    if (this.statusSnapshot.mode !== 'file' || !this.audioEl) {
      return this.getStatus();
    }

    if (this.statusSnapshot.isPaused) {
      if (this.audioCtx && this.audioCtx.state === 'suspended') {
        void this.audioCtx.resume();
      }
      void this.audioEl.play().catch((err) => {
        const msg = err instanceof Error && err.message ? err.message : String(err);
        this.cleanupActiveSource();
        this.setStatus({
          mode: 'error',
          active: false,
          fileName: null,
          isPaused: false,
          error: `恢复播放失败：${msg}`,
          sensitivity: this.sensitivity,
        });
      });
      this.setStatus({
        ...this.statusSnapshot,
        active: true,
        isPaused: false,
      });
    } else {
      this.audioEl.pause();
      this.setStatus({
        ...this.statusSnapshot,
        active: false,
        isPaused: true,
      });
    }

    return this.getStatus();
  }

  stop(): LipSyncStatus {
    this.sessionToken++;
    this.cleanupActiveSource();
    this.resetOutputState();
    this.setStatus({
      mode: 'idle',
      active: false,
      fileName: null,
      isPaused: false,
      error: null,
      sensitivity: this.sensitivity,
    });
    return this.getStatus();
  }

  /**
   * Zero-allocation hot-path sampler for 60fps rAF loops.
   * Returns a reused mutable `LipSyncFastOutput` (with reused `Float32Array` bars).
   * Skips `getByteFrequencyData` and FFT band integration completely during silence.
   */
  sampleFast(): LipSyncFastOutput {
    if (
      this.statusSnapshot.active &&
      this.analyser &&
      this.timeDomainBuffer &&
      this.freqBinsBuffer &&
      this.audioCtx
    ) {
      scratchFloats[1] = this.sensitivity;
      this.analyser.getFloatTimeDomainData(this.timeDomainBuffer);
      const aboveGate = scanTimeDomainIntoBars(
        this.timeDomainBuffer,
        this.fastOutput.waveformBars
      );
      let freqBins: Uint8Array | null = null;
      if (aboveGate) {
        this.analyser.getByteFrequencyData(this.freqBinsBuffer);
        freqBins = this.freqBinsBuffer;
      }
      finishAudioFrameInPlace(
        freqBins,
        this.bandRanges,
        this.audioCtx.sampleRate,
        this.smoothingState,
        this.fastOutput
      );
      return this.fastOutput;
    }

    analyzeAudioFrameInPlace(
      EMPTY_TIME_DOMAIN,
      null,
      this.audioCtx?.sampleRate ?? 48000,
      this.smoothingState,
      this.fastOutput,
      this.sensitivity
    );
    return this.fastOutput;
  }

  sample(): LipSyncFrameOutput {
    const fast = this.sampleFast();
    const srcBars = fast.waveformBars;
    const len = srcBars.length;
    const waveformBars = new Array<number>(len);
    for (let i = 0; i < len; i++) {
      waveformBars[i] = srcBars[i];
    }
    return {
      openY: fast.openY,
      form: fast.form,
      funnel: fast.funnel,
      pucker: fast.pucker,
      level: fast.level,
      vowel: fast.vowel,
      waveformBars,
    };
  }

  dispose(): void {
    this.stop();
    if (this.audioCtx) {
      const ctx = this.audioCtx;
      this.audioCtx = null;
      if (ctx.state !== 'closed') {
        void ctx.close().catch(() => {
          // Ignore close errors during teardown.
        });
      }
    }
  }
}
