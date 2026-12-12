import { createArkitRetargetState } from '../src/engine/arkitRetargeter';
import {
  computeTrackerBitmapSize,
  extractMediaPipeMatrixEulerDeg,
  FastMediaPipeRetargeter,
  mapMediaPipeToLive2DParams,
  stepRenderInterpolationInPlace,
  WEBCAM_FILTER_PRESETS,
  WEBCAM_PARAM_COUNT,
  type MediaPipeRawFacePose,
} from '../src/engine/webcamFaceTracker';

interface TestResult {
  name: string;
  passed: boolean;
  detail: string;
}

const results: TestResult[] = [];
const DEG = Math.PI / 180;

function assert(cond: boolean, msg: string): void {
  if (!cond) throw new Error(msg);
}

function assertClose(actual: number, expected: number, tol: number, label: string): void {
  const err = Math.abs(actual - expected);
  if (!Number.isFinite(err) || err > tol) {
    throw new Error(`${label}: expected ${expected}, got ${actual} (err=${err})`);
  }
}

function runTest(name: string, fn: () => string | void): void {
  try {
    const detail = fn() ?? 'ok';
    results.push({ name, passed: true, detail });
  } catch (err) {
    results.push({ name, passed: false, detail: err instanceof Error ? err.message : String(err) });
  }
}

/** Build column-major 4x4 matrix R = Ry(yaw) * Rx(pitch) * Rz(roll) with scale s */
function makeColMajorMat4(yawDeg: number, pitchDeg: number, rollDeg: number, scale = 1): number[] {
  const cy = Math.cos(yawDeg * DEG), sy = Math.sin(yawDeg * DEG);
  const cx = Math.cos(pitchDeg * DEG), sx = Math.sin(pitchDeg * DEG);
  const cz = Math.cos(rollDeg * DEG), sz = Math.sin(rollDeg * DEG);

  // Row-major R = Ry * Rx * Rz:
  const r00 = (cy * cz + sy * sx * sz) * scale;
  const r01 = (-cy * sz + sy * sx * cz) * scale;
  const r02 = (sy * cx) * scale;
  const r10 = (cx * sz) * scale;
  const r11 = (cx * cz) * scale;
  const r12 = (-sx) * scale;
  const r20 = (-sy * cz + cy * sx * sz) * scale;
  const r21 = (sy * sz + cy * sx * cz) * scale;
  const r22 = (cy * cx) * scale;

  // Store column-major
  return [
    r00, r10, r20, 0,
    r01, r11, r21, 0,
    r02, r12, r22, 0,
    0, 0, -40, 1,
  ];
}

runTest('extractMediaPipeMatrixEulerDeg extracts exact Y-X-Z Euler angles with scale normalization', () => {
  const mat = makeColMajorMat4(18, -12, 9, 2.5);
  const e = extractMediaPipeMatrixEulerDeg(mat);
  assert(e !== null, 'euler should not be null');
  assertClose(e!.yawDeg, 18, 1e-4, 'yaw');
  assertClose(e!.pitchDeg, -12, 1e-4, 'pitch');
  assertClose(e!.rollDeg, 9, 1e-4, 'roll');
  assert(extractMediaPipeMatrixEulerDeg([1, 2, 3]) === null, 'short matrix returns null');
  return `yaw=${e!.yawDeg.toFixed(2)}°, pitch=${e!.pitchDeg.toFixed(2)}°, roll=${e!.rollDeg.toFixed(2)}°`;
});

runTest('mapMediaPipeToLive2DParams honors calibration, mirror Left/Right swap, and crisp blink closure', () => {
  const neutral: MediaPipeRawFacePose = {
    yawDeg: 5,
    pitchDeg: -4,
    rollDeg: 2,
    blendshapes: { eyeBlinkLeft: 0.10, eyeBlinkRight: 0.12, jawOpen: 0.03 },
  };
  const live: MediaPipeRawFacePose = {
    yawDeg: 20, // +15 deg delta -> mirrored = -15 deg
    pitchDeg: -14, // -10 deg delta -> Live2D AngleY = +10 deg (look up)
    rollDeg: 10, // +8 deg delta -> Live2D AngleZ mirrored = +8 deg
    blendshapes: {
      eyeBlinkLeft: 0.80, // real left wink -> mirrored drives ParamEyeROpen = 0
      eyeBlinkRight: 0.12, // open -> mirrored drives ParamEyeLOpen = 1
      jawOpen: 0.55,
      mouthSmileLeft: 0.75,
      mouthSmileRight: 0.75,
    },
  };
  const state = createArkitRetargetState({ smoothing: false });
  const res = mapMediaPipeToLive2DParams(live, neutral, { mirrored: true, sensitivity: 1.0 }, state, 0.016);

  assertClose(res.params.ParamAngleX!, -15, 0.05, 'mirrored yaw');
  assertClose(res.params.ParamAngleY!, 10, 0.05, 'pitch up');
  assertClose(res.params.ParamAngleZ!, 8, 0.05, 'mirrored roll');
  assertClose(res.params.ParamEyeROpen!, 0, 1e-4, 'mirrored left blink closes ParamEyeROpen');
  assertClose(res.params.ParamEyeLOpen!, 1, 1e-4, 'open right eye keeps ParamEyeLOpen=1');
  assert((res.params.ParamMouthOpenY ?? 0) > 0.5, `expected jaw open > 0.5, got ${res.params.ParamMouthOpenY}`);
  assert((res.params.ParamCheek ?? 0) > 0.5, `expected smile blush > 0.5, got ${res.params.ParamCheek}`);
  assertClose(res.params.ParamBodyAngleX!, -15 * 0.34, 0.05, 'coupled body X');
  return `angle=(${res.params.ParamAngleX?.toFixed(1)}, ${res.params.ParamAngleY?.toFixed(1)}, ${res.params.ParamAngleZ?.toFixed(1)}), eyeL=${res.params.ParamEyeLOpen}, eyeR=${res.params.ParamEyeROpen}`;
});

runTest('mapMediaPipeToLive2DParams produces 0 NaNs under extreme / malformed inputs', () => {
  const bad: MediaPipeRawFacePose = {
    yawDeg: 240,
    pitchDeg: -180,
    rollDeg: 190,
    blendshapes: { jawOpen: Number.NaN, eyeBlinkLeft: 5, mouthFunnel: -3 },
  };
  const state = createArkitRetargetState({ smoothing: true });
  const res = mapMediaPipeToLive2DParams(bad, null, { mirrored: false, sensitivity: 3.0 }, state, 0.1);
  for (const [k, v] of Object.entries(res.params)) {
    assert(typeof v === 'number' && Number.isFinite(v), `non-finite ${k}=${v}`);
  }
  assert(res.params.ParamAngleX! >= -30 && res.params.ParamAngleX! <= 30, 'clamped AngleX');
  return `verified ${Object.keys(res.params).length} finite clamped params`;
});

runTest('computeTrackerBitmapSize preserves aspect ratio for 4:3, 16:9, and 1:1 webcams', () => {
  const s43 = computeTrackerBitmapSize(640, 480);
  assert(s43 !== null && s43.resizeWidth === 192 && s43.resizeHeight === 144, `640x480 -> ${JSON.stringify(s43)}`);
  const s169 = computeTrackerBitmapSize(1280, 720);
  assert(s169 !== null && s169.resizeWidth === 256 && s169.resizeHeight === 144, `1280x720 -> ${JSON.stringify(s169)}`);
  const s11 = computeTrackerBitmapSize(720, 720);
  assert(s11 !== null && s11.resizeWidth === 192 && s11.resizeHeight === 192, `720x720 -> ${JSON.stringify(s11)}`);
  assert(computeTrackerBitmapSize(160, 120) === null, 'small source should skip resize');
  assert(computeTrackerBitmapSize(0, 480) === null, 'zero dimension returns null');
  return `4:3=${s43!.resizeWidth}x${s43!.resizeHeight}, 16:9=${s169!.resizeWidth}x${s169!.resizeHeight}, 1:1=${s11!.resizeWidth}x${s11!.resizeHeight}`;
});

runTest('WEBCAM_FILTER_PRESETS low-latency preset cuts step-response lag vs balanced and smooth', () => {
  const m0 = new Float32Array(makeColMajorMat4(0, 0, 0));
  const mStep = new Float32Array(makeColMajorMat4(20, 0, 0));
  const scores = new Float32Array(52);
  const opts = { mirrored: false, sensitivity: 1.0 };

  const runStep = (preset: 'low-latency' | 'balanced' | 'smooth') => {
    const r = new FastMediaPipeRetargeter(WEBCAM_FILTER_PRESETS[preset]);
    r.calibrateFromCurrent(m0, scores);
    const out = new Float32Array(WEBCAM_PARAM_COUNT);
    r.process(m0, scores, opts, 0.0, out);
    // Measure yaw after 1 frame (16.7ms) and 2 frames (33.3ms)
    r.process(mStep, scores, opts, 1 / 60, out);
    const f1 = out[0];
    r.process(mStep, scores, opts, 2 / 60, out);
    const f2 = out[0];
    return { f1, f2 };
  };

  const low = runStep('low-latency');
  const bal = runStep('balanced');
  const smo = runStep('smooth');
  assert(low.f1 > bal.f1 && bal.f1 > smo.f1, `expected low.f1 (${low.f1}) > bal.f1 (${bal.f1}) > smo.f1 (${smo.f1})`);
  assert(low.f2 > 18.0, `low-latency should reach >90% of 20deg step within 33ms, got ${low.f2.toFixed(2)}`);

  // Live setFilterConfig preserves calibration
  const rLive = new FastMediaPipeRetargeter(WEBCAM_FILTER_PRESETS.smooth);
  rLive.calibrateFromCurrent(m0, null);
  assert(rLive.calibrated, 'head-only null-scores calibration succeeds');
  rLive.setFilterConfig(WEBCAM_FILTER_PRESETS['low-latency']);
  assert(rLive.calibrated, 'setFilterConfig preserves calibration');
  return `33ms step(20°): low=${low.f2.toFixed(2)}°, balanced=${bal.f2.toFixed(2)}°, smooth=${smo.f2.toFixed(2)}°`;
});

runTest('stepRenderInterpolationInPlace smoothly bridges 30Hz webcam updates across 120Hz render frames', () => {
  const display = new Float32Array(WEBCAM_PARAM_COUNT);
  const target = new Float32Array(WEBCAM_PARAM_COUNT);
  display[6] = 1; display[7] = 1; // eyes open
  target[0] = 20; // sudden 20 deg head turn
  target[6] = 0;  // sudden left blink closure

  const steps: number[] = [];
  for (let f = 0; f < 4; f++) {
    stepRenderInterpolationInPlace(display, target, 1 / 120, 'low-latency');
    steps.push(display[0]);
  }
  assert(steps[0] > 4 && steps[0] < steps[1] && steps[1] < steps[2] && steps[2] < steps[3], `expected strictly monotonic 120Hz steps, got ${steps}`);
  assert(steps[3] > 14 && steps[3] < 20, `33ms (4x120Hz) head chase should bridge smoothly without overshoot, got ${steps[3]}`);
  assert(display[6] < 0.15, `blink should close faster than head (>85% in 33ms), got eyeL=${display[6].toFixed(3)}`);
  return `120Hz bridge(20°): [${steps.map((v) => v.toFixed(1)).join(' -> ')}]°, blink33ms=${display[6].toFixed(3)}`;
});

let failed = 0;
for (const r of results) {
  console.log(`${r.passed ? '[PASS]' : '[FAIL]'} ${r.name} — ${r.detail}`);
  if (!r.passed) failed++;
}
console.log(`\nSummary: ${results.length - failed}/${results.length} passed`);
if (failed > 0) process.exit(1);
