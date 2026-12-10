import {
  ARKIT_52_NAMES,
  ARKIT_RETARGET_PARAMS,
  DEFAULT_MOUTH_CLOSE_THRESHOLD,
  DEFAULT_MOUTH_OPEN_THRESHOLD,
  OneEuroFilter,
  createArkitRetargetState,
  eulerDegToRotationMatrix3x3,
  normalizeArkitBlendshapeName,
  normalizeArkitBlendshapes,
  parseArkitJson,
  parseAudio2FaceCsv,
  retargetArkitFrame,
  rotationMatrix3x3ToEulerDeg,
} from '../src/engine/arkitRetargeter';
import { Live2DMotionPlayer } from '../src/engine/motionPlayer';
import {
  PARAM_DEFINITIONS,
  createDefaultParams,
  type ParamId,
} from '../src/types/live2d';

interface TestResult {
  name: string;
  passed: boolean;
  detail: string;
}

const results: TestResult[] = [];

function assert(cond: boolean, message: string): void {
  if (!cond) throw new Error(message);
}

function assertClose(actual: number, expected: number, tol: number, label: string): void {
  const err = Math.abs(actual - expected);
  if (!Number.isFinite(err) || err > tol) {
    throw new Error(
      `${label}: expected ${expected}, got ${actual} (err=${err.toExponential(3)} > tol=${tol.toExponential(3)})`
    );
  }
}

function assertThrows(fn: () => unknown, label: string): void {
  let threw = false;
  try {
    fn();
  } catch {
    threw = true;
  }
  if (!threw) {
    throw new Error(`${label}: expected function to throw`);
  }
}

function runTest(name: string, fn: () => string | void): void {
  try {
    const detail = fn() ?? 'ok';
    results.push({ name, passed: true, detail });
  } catch (err) {
    results.push({
      name,
      passed: false,
      detail: err instanceof Error ? err.message : String(err),
    });
  }
}

const PARAM_BOUNDS_MAP = new Map(PARAM_DEFINITIONS.map((d) => [d.id, d]));

function assertAllWithinBounds(params: Partial<Record<ParamId, number>>, context: string): void {
  for (const [k, v] of Object.entries(params)) {
    assert(typeof v === 'number' && Number.isFinite(v), `${context}: ${k} is not finite (${v})`);
    const def = PARAM_BOUNDS_MAP.get(k as ParamId);
    assert(Boolean(def), `${context}: unknown param ${k}`);
    assert(
      v! >= def!.min - 1e-9 && v! <= def!.max + 1e-9,
      `${context}: ${k}=${v} outside [${def!.min}, ${def!.max}]`
    );
  }
}

// ---------------------------------------------------------------------------
// Test 1: ARKIT_52_NAMES completeness & case-insensitive normalization
// ---------------------------------------------------------------------------
runTest('ARKIT_52_NAMES completeness & name normalization', () => {
  assert(ARKIT_52_NAMES.length === 52, `Expected 52 blendshapes, got ${ARKIT_52_NAMES.length}`);
  const unique = new Set(ARKIT_52_NAMES);
  assert(unique.size === 52, `Expected 52 unique blendshapes, got ${unique.size}`);

  // Every canonical name normalizes to itself in any casing or Audio2Face prefix
  for (const canonical of ARKIT_52_NAMES) {
    assert(
      normalizeArkitBlendshapeName(canonical) === canonical,
      `Canonical failed: ${canonical}`
    );
    assert(
      normalizeArkitBlendshapeName(`blendShapes.${canonical}`) === canonical,
      `Audio2Face prefix failed: ${canonical}`
    );
    const pascal = canonical[0].toUpperCase() + canonical.slice(1);
    assert(
      normalizeArkitBlendshapeName(`blendShapes.${pascal}`) === canonical,
      `Audio2Face PascalCase failed: ${pascal}`
    );
    assert(
      normalizeArkitBlendshapeName(canonical.toUpperCase()) === canonical,
      `UPPERCASE failed: ${canonical}`
    );
  }

  // Specific variant aliases
  assert(normalizeArkitBlendshapeName('  "blendShapes.JawOpen" ') === 'jawOpen', 'quoted A2F');
  assert(normalizeArkitBlendshapeName('jaw_open') === 'jawOpen', 'snake_case');
  assert(normalizeArkitBlendshapeName('eye-blink-left') === 'eyeBlinkLeft', 'kebab-case');
  assert(normalizeArkitBlendshapeName('eyeBlink_L') === 'eyeBlinkLeft', '_L suffix');
  assert(normalizeArkitBlendshapeName('eyeBlink_R') === 'eyeBlinkRight', '_R suffix');
  assert(normalizeArkitBlendshapeName('mouthSmileL') === 'mouthSmileLeft', 'short L suffix');
  assert(normalizeArkitBlendshapeName('browOuterUpR') === 'browOuterUpRight', 'short R suffix');
  assert(normalizeArkitBlendshapeName('arkit.tongueOut') === 'tongueOut', 'arkit prefix');
  assert(normalizeArkitBlendshapeName('mouthFunnel') === 'mouthFunnel', 'mouthFunnel intact');
  assert(normalizeArkitBlendshapeName('mouthRollLower') === 'mouthRollLower', 'mouthRollLower intact');
  assert(normalizeArkitBlendshapeName('mouthRollUpper') === 'mouthRollUpper', 'mouthRollUpper intact');
  assert(normalizeArkitBlendshapeName('unknown_channel') === null, 'unknown returns null');
  assert(normalizeArkitBlendshapeName('') === null, 'empty returns null');

  const normDict = normalizeArkitBlendshapes({
    'blendShapes.JawOpen': 1.5,
    EyeBlinkLeft: -0.2,
    tongue_out: 0.65,
    notARealShape: 0.9,
    cheekPuff: Number.NaN,
  });
  assertClose(normDict.jawOpen!, 1.0, 1e-9, 'clamp upper');
  assertClose(normDict.eyeBlinkLeft!, 0.0, 1e-9, 'clamp lower');
  assertClose(normDict.tongueOut!, 0.65, 1e-9, 'snake_case value');
  assert(normDict.cheekPuff === undefined, 'NaN dropped');
  assert(Object.keys(normDict).length === 3, 'unknown keys ignored');

  return '52 canonical shapes + prefix/case/suffix normalization verified';
});

// ---------------------------------------------------------------------------
// Test 2: 3x3 Rotation Matrix <-> Euler Degrees extraction & clamping
// ---------------------------------------------------------------------------
runTest('3x3 rotation matrix Euler extraction & head clamping', () => {
  // Identity
  const id = rotationMatrix3x3ToEulerDeg([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  assertClose(id.yawDeg, 0, 1e-6, 'identity yaw');
  assertClose(id.pitchDeg, 0, 1e-6, 'identity pitch');
  assertClose(id.rollDeg, 0, 1e-6, 'identity roll');

  // Pure axis + compound angle round-trips
  const testAngles: Array<[number, number, number]> = [
    [22, 0, 0],
    [-19, 0, 0],
    [0, 15, 0],
    [0, -24, 0],
    [0, 0, 18],
    [0, 0, -27],
    [18.5, -12.25, 9.75],
    [-25, 20, -15],
  ];
  for (const [yaw, pitch, roll] of testAngles) {
    const m = eulerDegToRotationMatrix3x3(yaw, pitch, roll);
    const out = rotationMatrix3x3ToEulerDeg(m);
    assertClose(out.yawDeg, yaw, 1e-5, `yaw(${yaw},${pitch},${roll})`);
    assertClose(out.pitchDeg, pitch, 1e-5, `pitch(${yaw},${pitch},${roll})`);
    assertClose(out.rollDeg, roll, 1e-5, `roll(${yaw},${pitch},${roll})`);
  }

  // Scaled / slightly noisy matrix orthonormalization
  const noisyMat = eulerDegToRotationMatrix3x3(14, -9, 7).map((v) => v * 1.08);
  const noisyOut = rotationMatrix3x3ToEulerDeg(noisyMat);
  assertClose(noisyOut.yawDeg, 14, 1e-4, 'scaled matrix yaw');
  assertClose(noisyOut.pitchDeg, -9, 1e-4, 'scaled matrix pitch');
  assertClose(noisyOut.rollDeg, 7, 1e-4, 'scaled matrix roll');

  // Gimbal lock (+90° pitch) produces finite angles with no NaN
  const gimbalMat = eulerDegToRotationMatrix3x3(25, 90, 0);
  const gimbalOut = rotationMatrix3x3ToEulerDeg(gimbalMat);
  assert(
    Number.isFinite(gimbalOut.yawDeg) &&
      Number.isFinite(gimbalOut.pitchDeg) &&
      Number.isFinite(gimbalOut.rollDeg),
    'gimbal lock outputs finite'
  );
  assertClose(gimbalOut.pitchDeg, 90, 1e-3, 'gimbal lock pitch');
  assertClose(gimbalOut.yawDeg, 25, 1e-3, 'gimbal lock yaw');

  // Head retargeting via 3x3 matrix + clamping to [-30, 30]
  const bigMat = eulerDegToRotationMatrix3x3(48, -42, 16);
  const { params: fromMat } = retargetArkitFrame({
    blendshapes: {},
    headRotMatrix3x3: bigMat,
  });
  assertClose(fromMat.ParamAngleX!, 30, 1e-5, 'clamped matrix yaw');
  assertClose(fromMat.ParamAngleY!, -30, 1e-5, 'clamped matrix pitch');
  assertClose(fromMat.ParamAngleZ!, 16, 1e-4, 'unclamped matrix roll');

  // Explicit degree overrides matrix axis when both are provided
  const { params: overridden } = retargetArkitFrame({
    blendshapes: {},
    headRotMatrix3x3: bigMat,
    headYawDeg: -11,
  });
  assertClose(overridden.ParamAngleX!, -11, 1e-6, 'explicit yaw overrides matrix');
  assertClose(overridden.ParamAngleZ!, 16, 1e-4, 'matrix roll preserved');

  return 'round-trip < 1e-5 deg, noisy matrix orthonormalized, gimbal lock & [-30,30] clamp verified';
});

// ---------------------------------------------------------------------------
// Test 3: All facial channels (Eyes, Brows, Mouth, Tongue, Cheek)
// ---------------------------------------------------------------------------
runTest('All facial channels retargeting accuracy & bounds', () => {
  // Neutral frame
  const { params: neutral } = retargetArkitFrame({ blendshapes: {} });
  assertAllWithinBounds(neutral, 'neutral');
  assertClose(neutral.ParamEyeLOpen!, 1, 1e-9, 'neutral eyeL');
  assertClose(neutral.ParamEyeROpen!, 1, 1e-9, 'neutral eyeR');
  assertClose(neutral.ParamEyeLSmile!, 0, 1e-9, 'neutral eyeLSmile');
  assertClose(neutral.ParamEyeBallX!, 0, 1e-9, 'neutral gazeX');
  assertClose(neutral.ParamEyeBallY!, 0, 1e-9, 'neutral gazeY');
  assertClose(neutral.ParamMouthOpenY!, 0, 1e-9, 'neutral mouthOpen');
  assertClose(neutral.ParamMouthClose!, 0, 1e-9, 'neutral mouthClose');
  assertClose(neutral.ParamMouthForm!, 0, 1e-9, 'neutral mouthForm');
  assertClose(neutral.ParamTongueOut!, 0, 1e-9, 'neutral tongueOut');
  assertClose(neutral.ParamCheekPuff!, 0, 1e-9, 'neutral cheekPuff');

  // Eyes: blink + wide + smile + gaze
  const { params: eyes } = retargetArkitFrame({
    blendshapes: {
      eyeBlinkLeft: 1.0,
      eyeWideLeft: 0.0,
      eyeBlinkRight: 0.0,
      eyeWideRight: 1.0,
      eyeSquintLeft: 0.4,
      cheekSquintLeft: 0.2,
      mouthSmileLeft: 0.8,
      eyeLookInLeft: 0.9,
      eyeLookOutRight: 0.7,
      eyeLookUpLeft: 0.6,
      eyeLookUpRight: 0.8,
    },
  });
  assertAllWithinBounds(eyes, 'eyes');
  assertClose(eyes.ParamEyeLOpen!, 0.0, 1e-6, 'full blink L');
  assertClose(eyes.ParamEyeROpen!, 1.25, 1e-6, 'full wide R');
  assertClose(eyes.ParamEyeLSmile!, 0.4 + 0.2 + 0.35 * 0.8, 1e-6, 'eyeLSmile formula');
  assertClose(eyes.ParamEyeBallX!, (0.9 + 0.7) * 0.5, 1e-6, 'gaze right +X');
  assertClose(eyes.ParamEyeBallY!, (0.6 + 0.8) * 0.5, 1e-6, 'gaze up +Y');

  // Gaze left & down
  const { params: gazeLD } = retargetArkitFrame({
    blendshapes: {
      eyeLookOutLeft: 1.0,
      eyeLookInRight: 1.0,
      eyeLookDownLeft: 0.5,
      eyeLookDownRight: 0.5,
    },
  });
  assertClose(gazeLD.ParamEyeBallX!, -1.0, 1e-6, 'gaze left -X');
  assertClose(gazeLD.ParamEyeBallY!, -0.5, 1e-6, 'gaze down -Y');

  // Brows: surprised vs angry vs asymmetric
  const { params: browSurprise } = retargetArkitFrame({
    blendshapes: { browInnerUp: 1.0, browOuterUpLeft: 1.0, browOuterUpRight: 1.0 },
  });
  assert(browSurprise.ParamBrowLY! > 0.9, 'surprise browLY high');
  assert(browSurprise.ParamBrowRY! > 0.9, 'surprise browRY high');
  assert(browSurprise.ParamBrowLAngle! > 0, 'surprise browLAngle uplifted');
  assert(browSurprise.ParamBrowLForm! > 0.9, 'surprise browLForm arched');

  const { params: browAngry } = retargetArkitFrame({
    blendshapes: { browDownLeft: 1.0, browDownRight: 0.8 },
  });
  assert(browAngry.ParamBrowLY! < -0.9, 'angry browLY lowered');
  assert(browAngry.ParamBrowLAngle! < -0.6, 'angry browLAngle furrowed');
  assert(browAngry.ParamBrowLForm! < -0.6, 'angry browLForm flat/down');
  assert(browAngry.ParamBrowRY! > browAngry.ParamBrowLY!, 'asymmetric brow R > L');

  // Mouth, Tongue, Cheek
  const { params: mouthRich } = retargetArkitFrame({
    blendshapes: {
      jawOpen: 0.8,
      mouthClose: 0.2,
      mouthSmileLeft: 0.9,
      mouthSmileRight: 0.7,
      mouthFrownLeft: 0.1,
      mouthFrownRight: 0.1,
      mouthFunnel: 0.65,
      mouthPucker: 0.45,
      mouthRight: 0.5,
      mouthLeft: 0.1,
      jawRight: 0.5,
      jawLeft: 0.0,
      tongueOut: 0.85,
      cheekPuff: 0.72,
    },
  });
  assertAllWithinBounds(mouthRich, 'mouthRich');
  const expectedRawOpen = 0.8 - 0.2;
  const expectedMouthOpen =
    (expectedRawOpen - DEFAULT_MOUTH_CLOSE_THRESHOLD) / (1 - DEFAULT_MOUTH_CLOSE_THRESHOLD);
  assertClose(mouthRich.ParamMouthOpenY!, expectedMouthOpen, 1e-6, 'jawOpen - mouthClose');
  assertClose(mouthRich.ParamMouthClose!, 0.2, 1e-6, 'ParamMouthClose');
  assertClose(mouthRich.ParamMouthForm!, 0.8 - 0.1, 1e-6, 'ParamMouthForm smile-frown');
  assertClose(mouthRich.ParamMouthFunnel!, 0.65, 1e-6, 'ParamMouthFunnel');
  assertClose(mouthRich.ParamMouthPucker!, 0.45, 1e-6, 'ParamMouthPucker');
  assertClose(mouthRich.ParamMouthX!, (0.5 - 0.1) + 0.4 * (0.5 - 0), 1e-6, 'ParamMouthX');
  assertClose(mouthRich.ParamTongueOut!, 0.85, 1e-6, 'ParamTongueOut');
  assertClose(mouthRich.ParamCheekPuff!, 0.72, 1e-6, 'ParamCheekPuff');

  // Bilabial M/B/P seal: jawOpen damped completely by mouthClose
  const { params: bilabial } = retargetArkitFrame({
    blendshapes: { jawOpen: 0.45, mouthClose: 0.45 },
  });
  assertClose(bilabial.ParamMouthOpenY!, 0, 1e-9, 'bilabial seal mouthOpenY === 0');
  assertClose(bilabial.ParamMouthClose!, 0.45, 1e-6, 'bilabial ParamMouthClose');

  // Negative mouth form (frown)
  const { params: frown } = retargetArkitFrame({
    blendshapes: { mouthFrownLeft: 0.9, mouthFrownRight: 0.9 },
  });
  assertClose(frown.ParamMouthForm!, -0.9, 1e-6, 'frown ParamMouthForm');

  return `all ${ARKIT_RETARGET_PARAMS.length} facial params verified within bounds`;
});

// ---------------------------------------------------------------------------
// Test 4: Mouth-open hysteresis deadzone [0.03, 0.08] stability
// ---------------------------------------------------------------------------
runTest('Mouth-open hysteresis deadzone prevents closed/open flicker', () => {
  let state = createArkitRetargetState();
  assert(state.mouthIsOpen === false, 'initial closed');

  // Noise inside deadzone [0.03, 0.08) while closed must NEVER trigger open
  const closedJitter = [0.0, 0.02, 0.04, 0.06, 0.075, 0.05, 0.079, 0.035];
  for (const jaw of closedJitter) {
    const r = retargetArkitFrame({ blendshapes: { jawOpen: jaw } }, state);
    assert(r.nextState.mouthIsOpen === false, `flickered open at jawOpen=${jaw}`);
    assertClose(r.params.ParamMouthOpenY!, 0, 1e-9, `closed output at jawOpen=${jaw}`);
    state = r.nextState;
  }

  // Crossing >= 0.08 opens the mouth
  const opened = retargetArkitFrame(
    { blendshapes: { jawOpen: DEFAULT_MOUTH_OPEN_THRESHOLD } },
    state
  );
  assert(opened.nextState.mouthIsOpen === true, 'opens at 0.08');
  assert(opened.params.ParamMouthOpenY! > 0, 'ParamMouthOpenY > 0 when opened');
  // Verify prevState was NOT mutated
  assert(state.mouthIsOpen === false, 'prevState remained immutable');
  state = opened.nextState;

  // Dipping inside (0.03, 0.08) while open must stay open (no chatter!)
  const openJitter = [0.07, 0.05, 0.035, 0.06, 0.031, 0.075];
  for (const jaw of openJitter) {
    const r = retargetArkitFrame({ blendshapes: { jawOpen: jaw } }, state);
    assert(r.nextState.mouthIsOpen === true, `flickered closed at jawOpen=${jaw}`);
    assert(r.params.ParamMouthOpenY! > 0, `open output > 0 at jawOpen=${jaw}`);
    state = r.nextState;
  }

  // Dropping <= 0.03 closes cleanly
  const closed = retargetArkitFrame(
    { blendshapes: { jawOpen: DEFAULT_MOUTH_CLOSE_THRESHOLD } },
    state
  );
  assert(closed.nextState.mouthIsOpen === false, 'closes at 0.03');
  assertClose(closed.params.ParamMouthOpenY!, 0, 1e-9, 'closed output returns to 0');

  // Re-entering deadzone after close stays closed
  const stillClosed = retargetArkitFrame({ blendshapes: { jawOpen: 0.06 } }, closed.nextState);
  assert(stillClosed.nextState.mouthIsOpen === false, 'stays closed after re-entering 0.06');
  assertClose(stillClosed.params.ParamMouthOpenY!, 0, 1e-9, 'still 0');

  return 'Schmitt-trigger [0.03, 0.08] hysteresis verified with zero flicker & immutable state';
});

// ---------------------------------------------------------------------------
// Test 5: OneEuroFilter jitter suppression & adaptive responsiveness
// ---------------------------------------------------------------------------
runTest('OneEuroFilter jitter attenuation, speed adaptation & streaming retarget', () => {
  // 1) High-frequency jitter suppression around stationary signal 0.5
  const fSmooth = new OneEuroFilter({ minCutoff: 1.0, beta: 0.01, dCutoff: 1.0 });
  const dt = 1 / 60;
  const rawSamples: number[] = [];
  const filteredSamples: number[] = [];
  for (let i = 0; i < 120; i++) {
    const noise = (i % 2 === 0 ? 1 : -1) * 0.08;
    const raw = 0.5 + noise;
    rawSamples.push(raw);
    filteredSamples.push(fSmooth.filter(raw, i * dt));
  }
  const variance = (arr: number[]) => {
    const slice = arr.slice(30);
    const mean = slice.reduce((a, b) => a + b, 0) / slice.length;
    return slice.reduce((a, b) => a + (b - mean) ** 2, 0) / slice.length;
  };
  const rawVar = variance(rawSamples);
  const filtVar = variance(filteredSamples);
  assert(
    filtVar < rawVar * 0.05,
    `Expected >95% jitter variance reduction: rawVar=${rawVar}, filtVar=${filtVar}`
  );

  // 2) Adaptive cutoff: higher beta reduces lag on rapid step jump
  const fStatic = new OneEuroFilter(1.0, 0.0, 1.0); // positional ctor
  const fAdaptive = new OneEuroFilter(1.0, 2.0, 1.0);
  for (let i = 0; i < 10; i++) {
    fStatic.filter(0, i * dt);
    fAdaptive.filter(0, i * dt);
  }
  let staticAfter = 0;
  let adaptiveAfter = 0;
  for (let i = 10; i < 15; i++) {
    staticAfter = fStatic.filter(1.0, i * dt);
    adaptiveAfter = fAdaptive.filter(1.0, i * dt);
  }
  assert(
    adaptiveAfter > staticAfter + 0.15,
    `Expected adaptive filter (${adaptiveAfter}) to beat static (${staticAfter}) on fast step`
  );

  // 3) Duplicate timestamp & NaN guards + clone/reset
  const fGuard = new OneEuroFilter(1.5, 0.05, 1.0);
  assertClose(fGuard.filter(0.4, 1.0), 0.4, 1e-9, 'first sample');
  assertClose(fGuard.filter(0.9, 1.0), 0.4, 1e-9, 'duplicate timestamp ignored');
  assertClose(fGuard.filter(Number.NaN, 1.05), 0.4, 1e-9, 'NaN ignored');
  const cloned = fGuard.clone();
  assertClose(cloned.filter(0.8, 1.05), fGuard.filter(0.8, 1.05), 1e-9, 'clone parity');
  cloned.reset();
  assert(cloned.lastValue === null, 'reset clears lastValue');

  // 4) Streaming retargetArkitFrame with OneEuroFilter enabled & non-mutating prevState
  let streamState = createArkitRetargetState({
    smoothing: { minCutoff: 1.2, beta: 0.05, dCutoff: 1.0 },
  });
  let maxSmoothedSwing = 0;
  let prevY = 0;
  for (let i = 0; i < 40; i++) {
    const jitterJaw = 0.6 + (i % 2 === 0 ? 0.12 : -0.12);
    const prevSnapshot = streamState.filters?.ParamMouthOpenY?.lastValue ?? null;
    const { params, nextState } = retargetArkitFrame(
      { blendshapes: { jawOpen: jitterJaw }, timestampSec: i * dt },
      streamState
    );
    assert(
      (streamState.filters?.ParamMouthOpenY?.lastValue ?? null) === prevSnapshot,
      'prevState filter was mutated'
    );
    if (i > 15) {
      maxSmoothedSwing = Math.max(maxSmoothedSwing, Math.abs(params.ParamMouthOpenY! - prevY));
    }
    prevY = params.ParamMouthOpenY!;
    streamState = nextState;
  }
  assert(
    maxSmoothedSwing < 0.06,
    `Expected smoothed frame-to-frame swing < 0.06 vs raw 0.24, got ${maxSmoothedSwing}`
  );

  return `jitter var reduced ${((1 - filtVar / rawVar) * 100).toFixed(1)}%, adaptive step=${adaptiveAfter.toFixed(3)} vs static=${staticAfter.toFixed(3)}`;
});

// ---------------------------------------------------------------------------
// Test 6: parseAudio2FaceCsv (Audio2Face standard, SMPTE, head pose, matrix)
// ---------------------------------------------------------------------------
runTest('parseAudio2FaceCsv parses Audio2Face-3D & LiveLink CSV formats', () => {
  // Standard NVIDIA Audio2Face-3D CSV (UTF-8 BOM + leading empty index col + CRLF + blendShapes.<Name>)
  const a2fCsv =
    '\uFEFF,timeCode,blendShapes.JawOpen,blendShapes.MouthClose,blendShapes.EyeBlinkLeft,blendShapes.MouthSmileLeft,blendShapes.MouthSmileRight,blendShapes.TongueOut,headYawDeg,headPitchDeg\r\n' +
    '0,0.000,0.00,0.00,0.00,0.00,0.00,0.00,0.0,0.0\r\n' +
    '1,0.500,0.80,0.10,1.00,0.60,0.60,0.50,15.0,-10.0\r\n' +
    '2,1.000,0.00,0.00,0.00,0.00,0.00,0.00,-12.0,5.0\r\n';

  const clip = parseAudio2FaceCsv(a2fCsv, 'speech_take01.csv', 30);
  assert(clip.sourceFormat === 'arkit', `Expected sourceFormat 'arkit', got ${clip.sourceFormat}`);
  assert(clip.name === 'speech_take01', `Expected stripped name, got ${clip.name}`);
  assertClose(clip.duration, 1.0, 1e-6, 'CSV duration');

  const trackByParam = new Map(clip.tracks.map((tr) => [tr.param, tr]));
  assert(trackByParam.has('ParamMouthOpenY'), 'has ParamMouthOpenY');
  assert(trackByParam.has('ParamMouthClose'), 'has ParamMouthClose');
  assert(trackByParam.has('ParamEyeLOpen'), 'has ParamEyeLOpen');
  assert(trackByParam.has('ParamMouthForm'), 'has ParamMouthForm');
  assert(trackByParam.has('ParamTongueOut'), 'has ParamTongueOut');
  assert(trackByParam.has('ParamAngleX'), 'has ParamAngleX');
  assert(trackByParam.has('ParamAngleY'), 'has ParamAngleY');
  // Unreferenced neutral channels should be omitted
  assert(!trackByParam.has('ParamCheekPuff'), 'neutral ParamCheekPuff omitted');

  const mouthTrack = trackByParam.get('ParamMouthOpenY')!;
  assertClose(mouthTrack.keyframes[1].t, 0.5, 1e-6, 'mid keyframe t');
  assertClose(
    mouthTrack.keyframes[1].v,
    (0.7 - DEFAULT_MOUTH_CLOSE_THRESHOLD) / (1 - DEFAULT_MOUTH_CLOSE_THRESHOLD),
    1e-5,
    'mid ParamMouthOpenY'
  );
  assertClose(trackByParam.get('ParamEyeLOpen')!.keyframes[1].v, 0.0, 1e-6, 'blink at t=0.5');
  assertClose(trackByParam.get('ParamAngleX')!.keyframes[1].v, 15.0, 1e-6, 'yaw at t=0.5');
  assertClose(trackByParam.get('ParamAngleY')!.keyframes[1].v, -10.0, 1e-6, 'pitch at t=0.5');
  assertClose(trackByParam.get('ParamTongueOut')!.keyframes[1].v, 0.5, 1e-6, 'tongue at t=0.5');

  // SMPTE timecode + radian head yaw + 3x3 matrix fallback
  const mat1 = eulerDegToRotationMatrix3x3(20, -8, 6);
  const smpteCsv = [
    'Timecode,jawOpen,r00,r01,r02,r10,r11,r12,r20,r21,r22',
    '01:00:00:00,0.0,1,0,0,0,1,0,0,0,1',
    `01:00:00:15,0.6,${mat1.join(',')}`,
    '01:00:01:00,0.0,1,0,0,0,1,0,0,0,1',
  ].join('\n');
  const smpteClip = parseAudio2FaceCsv(smpteCsv, 'smpte_clip', 30);
  assertClose(smpteClip.duration, 1.0, 1e-5, 'SMPTE normalized duration');
  const smpteTracks = new Map(smpteClip.tracks.map((tr) => [tr.param, tr]));
  assertClose(smpteTracks.get('ParamAngleX')!.keyframes[1].v, 20, 1e-4, 'CSV matrix yaw');
  assertClose(smpteTracks.get('ParamAngleY')!.keyframes[1].v, -8, 1e-4, 'CSV matrix pitch');
  assertClose(smpteTracks.get('ParamAngleZ')!.keyframes[1].v, 6, 1e-4, 'CSV matrix roll');

  // Frame-index-only CSV (no timeCode column)
  const frameCsv = ['frame,cheekPuff', '10,0.0', '25,0.9', '40,0.0'].join('\n');
  const frameClip = parseAudio2FaceCsv(frameCsv, 'frame_only', 30);
  assertClose(frameClip.duration, 1.0, 1e-5, 'frame-based duration');
  assertClose(
    frameClip.tracks.find((t) => t.param === 'ParamCheekPuff')!.keyframes[1].v,
    0.9,
    1e-6,
    'cheekPuff peak'
  );

  // Malformed CSVs throw cleanly
  assertThrows(() => parseAudio2FaceCsv(''), 'empty CSV');
  assertThrows(() => parseAudio2FaceCsv('colA,colB\n1,2'), 'no recognized ARKit columns');

  return `A2F CSV (${clip.tracks.length} tracks), SMPTE+matrix CSV, and frame-index CSV parsed cleanly`;
});

// ---------------------------------------------------------------------------
// Test 7: parseArkitJson (Structured frames + Audio2Face weightMat/facemask)
// ---------------------------------------------------------------------------
runTest('parseArkitJson parses structured frames & Audio2Face weightMat/facemask JSON', () => {
  // Format A: Structured frames JSON with nested 3x3 headRotMatrix
  const rotMat = eulerDegToRotationMatrix3x3(-14, 11, -5);
  const nestedMat = [
    [rotMat[0], rotMat[1], rotMat[2]],
    [rotMat[3], rotMat[4], rotMat[5]],
    [rotMat[6], rotMat[7], rotMat[8]],
  ];
  const structuredJson = {
    fps: 30,
    frames: [
      { t: 0.0, blendshapes: { jawOpen: 0.0, mouthPucker: 0.0 }, headYaw: 0 },
      {
        t: 0.5,
        blendshapes: { jawOpen: 0.75, mouthPucker: 0.8, cheekPuff: 0.5 },
        headRotMatrix: nestedMat,
      },
      { t: 1.0, blendshapes: { jawOpen: 0.0, mouthPucker: 0.0 }, headYaw: 0 },
    ],
  };

  const clipA = parseArkitJson(structuredJson, 'webcam_take');
  assert(clipA.sourceFormat === 'arkit', 'Format A sourceFormat === arkit');
  assertClose(clipA.duration, 1.0, 1e-6, 'Format A duration');
  const mapA = new Map(clipA.tracks.map((tr) => [tr.param, tr]));
  assertClose(mapA.get('ParamMouthPucker')!.keyframes[1].v, 0.8, 1e-6, 'Format A pucker');
  assertClose(mapA.get('ParamCheekPuff')!.keyframes[1].v, 0.5, 1e-6, 'Format A cheekPuff');
  assertClose(mapA.get('ParamAngleX')!.keyframes[1].v, -14, 1e-4, 'Format A matrix yaw');
  assertClose(mapA.get('ParamAngleY')!.keyframes[1].v, 11, 1e-4, 'Format A matrix pitch');
  assertClose(mapA.get('ParamAngleZ')!.keyframes[1].v, -5, 1e-4, 'Format A matrix roll');

  // Format B1: Audio2Face JSON `{ exportFps, facsNames, weightMat }` (as JSON string)
  const a2fJsonStr = JSON.stringify({
    exportFps: 20,
    numPoses: 4,
    numFrames: 3,
    facsNames: ['blendShapes.JawOpen', 'blendShapes.MouthFunnel', 'blendShapes.TongueOut', 'EyeBlinkRight'],
    weightMat: [
      [0.0, 0.0, 0.0, 0.0],
      [0.9, 0.85, 0.6, 1.0],
      [0.0, 0.0, 0.0, 0.0],
    ],
  });
  const clipB1 = parseArkitJson(a2fJsonStr, 'a2f_bsweight.json');
  assert(clipB1.sourceFormat === 'arkit', 'Format B1 sourceFormat === arkit');
  assertClose(clipB1.duration, 2 / 20, 1e-6, 'Format B1 duration (3 frames @ 20fps = 0.1s)');
  const mapB1 = new Map(clipB1.tracks.map((tr) => [tr.param, tr]));
  assertClose(mapB1.get('ParamMouthFunnel')!.keyframes[1].v, 0.85, 1e-6, 'Format B1 funnel');
  assertClose(mapB1.get('ParamTongueOut')!.keyframes[1].v, 0.6, 1e-6, 'Format B1 tongue');
  assertClose(mapB1.get('ParamEyeROpen')!.keyframes[1].v, 0.0, 1e-6, 'Format B1 eyeROpen');

  // Format B2: `{ exportFps, facemask, names }` with transposed [numPoses][numFrames]
  const clipB2 = parseArkitJson({
    exportFps: 10,
    numPoses: 2,
    numFrames: 4,
    names: ['jawOpen', 'mouthClose'],
    facemask: [
      [0.0, 0.5, 0.5, 0.0], // jawOpen across 4 frames
      [0.0, 0.0, 0.5, 0.0], // mouthClose seals frame 2 (bilabial!)
    ],
  });
  assert(clipB2.sourceFormat === 'arkit', 'Format B2 sourceFormat === arkit');
  assertClose(clipB2.duration, 0.3, 1e-6, 'Format B2 duration');
  const mapB2 = new Map(clipB2.tracks.map((tr) => [tr.param, tr]));
  assert(mapB2.get('ParamMouthOpenY')!.keyframes[1].v > 0.4, 'frame 1 open');
  assertClose(mapB2.get('ParamMouthOpenY')!.keyframes[2].v, 0.0, 1e-6, 'frame 2 sealed by mouthClose');
  assertClose(mapB2.get('ParamMouthClose')!.keyframes[2].v, 0.5, 1e-6, 'frame 2 ParamMouthClose=0.5');

  // Invalid inputs throw
  assertThrows(() => parseArkitJson(null), 'null JSON');
  assertThrows(() => parseArkitJson('{bad json'), 'malformed JSON string');
  assertThrows(() => parseArkitJson({ foo: 'bar' }), 'unrecognized JSON schema');

  return 'Format A, Audio2Face weightMat JSON string, and transposed facemask JSON all verified';
});

// ---------------------------------------------------------------------------
// Test 8: End-to-end playback integration with Live2DMotionPlayer
// ---------------------------------------------------------------------------
runTest('Parsed ARKit MotionClip plays cleanly in Live2DMotionPlayer', () => {
  const csv = [
    'timeCode,blendShapes.JawOpen,blendShapes.MouthClose,blendShapes.TongueOut,headYawDeg',
    '0.0,0.0,0.0,0.0,0.0',
    '0.5,0.9,0.0,0.7,20.0',
    '1.0,0.4,0.4,0.0,-15.0',
    '1.5,0.0,0.0,0.0,0.0',
  ].join('\n');

  const clip = parseAudio2FaceCsv(csv, 'player_integration', 30);
  const player = new Live2DMotionPlayer();
  player.registerClip(clip);
  player.play(clip.id, { loop: false });

  const base = createDefaultParams();
  let peakMouthOpen = 0;
  let peakMouthClose = 0;
  let peakTongue = 0;
  let peakAngleX = 0;

  for (let step = 0; step < 90; step++) {
    const { params: out } = player.apply(1 / 60, base);
    assertAllWithinBounds(out, `player step ${step}`);
    if (out.ParamMouthOpenY > peakMouthOpen) peakMouthOpen = out.ParamMouthOpenY;
    if (out.ParamMouthClose > peakMouthClose) peakMouthClose = out.ParamMouthClose;
    if (out.ParamTongueOut > peakTongue) peakTongue = out.ParamTongueOut;
    if (out.ParamAngleX > peakAngleX) peakAngleX = out.ParamAngleX;
  }

  assert(peakMouthOpen > 0.8, `Expected peakMouthOpen > 0.8, got ${peakMouthOpen}`);
  assert(peakMouthClose > 0.35, `Expected peakMouthClose > 0.35, got ${peakMouthClose}`);
  assert(peakTongue > 0.65, `Expected peakTongue > 0.65, got ${peakTongue}`);
  assert(peakAngleX > 18, `Expected peakAngleX > 18, got ${peakAngleX}`);

  return `peaks: mouthOpen=${peakMouthOpen.toFixed(2)}, mouthClose=${peakMouthClose.toFixed(2)}, tongue=${peakTongue.toFixed(2)}, yaw=${peakAngleX.toFixed(1)}°`;
});

// ---------------------------------------------------------------------------
// Report & Exit
// ---------------------------------------------------------------------------
let passedCount = 0;
for (const r of results) {
  const tag = r.passed ? '[PASS]' : '[FAIL]';
  console.log(`${tag} ${r.name} — ${r.detail}`);
  if (r.passed) passedCount++;
}
console.log(`\nSummary: ${passedCount}/${results.length} passed`);
if (passedCount !== results.length) {
  process.exit(1);
}
