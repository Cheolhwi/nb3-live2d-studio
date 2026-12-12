import {
  analyzeAudioFrame,
  createInitialLipSyncSmoothingState,
  Live2DLipSyncEngine,
  type LipSyncFrameOutput,
  type LipSyncSmoothingState,
} from '../src/engine/lipSync';

const SAMPLE_RATE = 48000;
const FFT_SIZE = 1024;
const FREQ_BIN_COUNT = FFT_SIZE / 2;

interface TestResult {
  name: string;
  passed: boolean;
  detail: string;
}

const results: TestResult[] = [];

function assert(cond: boolean, message: string): void {
  if (!cond) {
    throw new Error(message);
  }
}

function assertAllFiniteAndInRange(out: LipSyncFrameOutput, label: string): void {
  const scalars: Array<[string, number, number, number]> = [
    ['openY', out.openY, 0, 1],
    ['form', out.form, -1, 1],
    ['funnel', out.funnel, 0, 1],
    ['pucker', out.pucker, 0, 1],
    ['level', out.level, 0, 1],
  ];
  for (const [name, value, min, max] of scalars) {
    assert(Number.isFinite(value), `${label}: ${name} is not finite (${value})`);
    assert(value >= min && value <= max, `${label}: ${name}=${value} outside [${min}, ${max}]`);
  }
  assert(out.waveformBars.length > 0, `${label}: waveformBars should not be empty`);
  for (let i = 0; i < out.waveformBars.length; i++) {
    const bar = out.waveformBars[i];
    assert(Number.isFinite(bar), `${label}: waveformBars[${i}] is not finite (${bar})`);
    assert(bar >= 0 && bar <= 1, `${label}: waveformBars[${i}]=${bar} outside [0, 1]`);
  }
}

function makeSineTimeDomain(freqHz: number, amplitude: number, length = FFT_SIZE): Float32Array {
  const buf = new Float32Array(length);
  for (let i = 0; i < length; i++) {
    buf[i] = amplitude * Math.sin((2 * Math.PI * freqHz * i) / SAMPLE_RATE);
  }
  return buf;
}

function makeFormantFreqBins(
  peaks: Array<{ hz: number; magnitude: number; bandwidthHz?: number }>,
  noiseFloor = 0
): Uint8Array {
  const bins = new Uint8Array(FREQ_BIN_COUNT);
  const nyquist = SAMPLE_RATE * 0.5;
  const hzPerBin = nyquist / FREQ_BIN_COUNT;

  for (let i = 0; i < FREQ_BIN_COUNT; i++) {
    const hz = i * hzPerBin;
    let mag = noiseFloor;
    for (const peak of peaks) {
      const sigma = (peak.bandwidthHz ?? 140) * 0.5;
      const dist = hz - peak.hz;
      const contrib = peak.magnitude * Math.exp(-(dist * dist) / (2 * sigma * sigma));
      if (contrib > mag) mag = contrib;
    }
    bins[i] = Math.max(0, Math.min(255, Math.round(mag)));
  }
  return bins;
}

function runTest(name: string, fn: () => string | void): void {
  try {
    const detail = fn() ?? 'ok';
    results.push({ name, passed: true, detail });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    results.push({ name, passed: false, detail: message });
  }
}

// 1. Silence buffer produces openY === 0, vowel === 'REST', all waveform bars 0, 0 NaNs
runTest('1. Silence buffer produces rest state with zeroed waveform and no NaNs', () => {
  const silenceTime = new Float32Array(FFT_SIZE);
  const silenceFreq = new Uint8Array(FREQ_BIN_COUNT);
  const prev: LipSyncSmoothingState = { openY: 0, form: 0.25, funnel: 0, pucker: 0, level: 0 };

  const { output, nextState } = analyzeAudioFrame(silenceTime, silenceFreq, SAMPLE_RATE, prev, 1.0, 24);
  assertAllFiniteAndInRange(output, 'silence');
  assert(output.openY === 0, `expected openY === 0, got ${output.openY}`);
  assert(output.vowel === 'REST', `expected vowel === 'REST', got ${output.vowel}`);
  assert(output.waveformBars.length === 24, `expected 24 waveform bars, got ${output.waveformBars.length}`);
  assert(
    output.waveformBars.every((b) => b === 0),
    `expected all waveform bars to be 0, got [${output.waveformBars.join(', ')}]`
  );
  assert(nextState.openY === 0 && nextState.level === 0, 'nextState should remain zeroed');

  // Sub-noise-gate low-level hum should also gate cleanly to REST & 0
  const subGateTime = makeSineTimeDomain(200, 0.008);
  const subGate = analyzeAudioFrame(subGateTime, silenceFreq, SAMPLE_RATE, prev, 1.0, 24).output;
  assert(subGate.openY === 0 && subGate.vowel === 'REST', 'sub-gate noise must stay gated to REST');
  assert(subGate.waveformBars.every((b) => b === 0), 'sub-gate waveform bars must remain 0');

  return `openY=${output.openY}, vowel=${output.vowel}, bars=24x0`;
});

// 2. Low-frequency 300 Hz formant produces O/U with funnel > 0.25 || pucker > 0.25 and openY > 0.2
runTest('2. Low-frequency 300 Hz formant classifies as O/U with rounded lip shape', () => {
  const timeDomain = makeSineTimeDomain(300, 0.35);
  const freqBins = makeFormantFreqBins([{ hz: 300, magnitude: 230, bandwidthHz: 140 }], 4);
  const prev = createInitialLipSyncSmoothingState();

  const { output } = analyzeAudioFrame(timeDomain, freqBins, SAMPLE_RATE, prev, 1.0, 24);
  assertAllFiniteAndInRange(output, '300Hz');
  assert(
    output.vowel === 'O' || output.vowel === 'U',
    `expected vowel O or U, got ${output.vowel}`
  );
  assert(
    output.funnel > 0.25 || output.pucker > 0.25,
    `expected funnel > 0.25 || pucker > 0.25, got funnel=${output.funnel.toFixed(3)}, pucker=${output.pucker.toFixed(3)}`
  );
  assert(output.openY > 0.2, `expected openY > 0.2, got ${output.openY.toFixed(3)}`);

  // Also test smaller amplitude 300 Hz formant triggers U with high pucker
  const softTime = makeSineTimeDomain(300, 0.11);
  const softOut = analyzeAudioFrame(softTime, freqBins, SAMPLE_RATE, prev, 1.0, 24).output;
  assert(softOut.vowel === 'U', `expected smaller 300 Hz opening to classify as U, got ${softOut.vowel}`);
  assert(softOut.pucker > 0.25, `expected soft U pucker > 0.25, got ${softOut.pucker.toFixed(3)}`);

  return `loud=${output.vowel} (openY=${output.openY.toFixed(3)}, funnel=${output.funnel.toFixed(3)}, pucker=${output.pucker.toFixed(3)}), soft=${softOut.vowel}`;
});

// 3. Mid-frequency 1100 Hz formant produces A with openY > 0.3 and positive form
runTest('3. Mid-frequency 1100 Hz formant classifies as A with openY > 0.3 and positive form', () => {
  const timeDomain = makeSineTimeDomain(1100, 0.35);
  const freqBins = makeFormantFreqBins([{ hz: 1100, magnitude: 235, bandwidthHz: 220 }], 3);
  const prev = createInitialLipSyncSmoothingState();

  const { output } = analyzeAudioFrame(timeDomain, freqBins, SAMPLE_RATE, prev, 1.0, 24);
  assertAllFiniteAndInRange(output, '1100Hz');
  assert(output.vowel === 'A', `expected vowel === 'A', got ${output.vowel}`);
  assert(output.openY > 0.3, `expected openY > 0.3, got ${output.openY.toFixed(3)}`);
  assert(output.form > 0, `expected positive form, got ${output.form.toFixed(3)}`);

  return `vowel=${output.vowel}, openY=${output.openY.toFixed(3)}, form=${output.form.toFixed(3)}`;
});

// 4. High-frequency 2600 Hz formant produces I with high form > 0.45 and funnel < 0.15
runTest('4. High-frequency 2600 Hz formant classifies as I with wide form and minimal funnel', () => {
  const timeDomain = makeSineTimeDomain(2600, 0.3);
  const freqBins = makeFormantFreqBins([{ hz: 2600, magnitude: 230, bandwidthHz: 260 }], 3);
  const prev = createInitialLipSyncSmoothingState();

  const { output } = analyzeAudioFrame(timeDomain, freqBins, SAMPLE_RATE, prev, 1.0, 24);
  assertAllFiniteAndInRange(output, '2600Hz');
  assert(output.vowel === 'I', `expected vowel === 'I', got ${output.vowel}`);
  assert(output.form > 0.45, `expected form > 0.45, got ${output.form.toFixed(3)}`);
  assert(output.funnel < 0.15, `expected funnel < 0.15, got ${output.funnel.toFixed(3)}`);

  return `vowel=${output.vowel}, form=${output.form.toFixed(3)}, funnel=${output.funnel.toFixed(3)}`;
});

// 5. Attack is faster than release (1-frame onset > 45% of target; 1-frame silence release < 40%)
runTest('5. Asymmetric smoothing: fast speech attack (>45%) and smooth silence release (<40%)', () => {
  const speechTime = makeSineTimeDomain(1100, 0.32);
  const speechFreq = makeFormantFreqBins([{ hz: 1100, magnitude: 220 }]);
  const silenceTime = new Float32Array(FFT_SIZE);
  const silenceFreq = new Uint8Array(FREQ_BIN_COUNT);

  // Run many frames to find steady-state target openY
  let steadyState = createInitialLipSyncSmoothingState();
  for (let i = 0; i < 40; i++) {
    steadyState = analyzeAudioFrame(speechTime, speechFreq, SAMPLE_RATE, steadyState, 1.0, 24).nextState;
  }
  const targetOpenY = steadyState.openY;
  assert(targetOpenY > 0.5, `expected strong steady-state targetOpenY, got ${targetOpenY.toFixed(3)}`);

  // 1-frame speech onset from rest
  const restState = createInitialLipSyncSmoothingState();
  const onset = analyzeAudioFrame(speechTime, speechFreq, SAMPLE_RATE, restState, 1.0, 24).output;
  const attackFraction = onset.openY / targetOpenY;
  assert(
    attackFraction > 0.45,
    `expected 1-frame attack > 45% of target, got ${(attackFraction * 100).toFixed(1)}%`
  );

  // 1-frame silence release from steady-state open mouth
  const release = analyzeAudioFrame(silenceTime, silenceFreq, SAMPLE_RATE, steadyState, 1.0, 24).output;
  const decayFraction = (steadyState.openY - release.openY) / steadyState.openY;
  assert(
    decayFraction > 0 && decayFraction < 0.4,
    `expected 1-frame release decay in (0%, 40%), got ${(decayFraction * 100).toFixed(1)}%`
  );
  assert(
    attackFraction > decayFraction,
    `expected attack (${attackFraction.toFixed(3)}) > release (${decayFraction.toFixed(3)})`
  );

  return `attack=${(attackFraction * 100).toFixed(1)}%, release=${(decayFraction * 100).toFixed(1)}%`;
});

// 6. Sensitivity scaling increases openY monotonically and strictly clamps outputs within [0, 1] / [-1, 1]
runTest('6. Sensitivity increases openY monotonically and strictly clamps extreme inputs', () => {
  const gentleSpeech = makeSineTimeDomain(1000, 0.08);
  const freqBins = makeFormantFreqBins([{ hz: 1000, magnitude: 200 }]);
  const rest = createInitialLipSyncSmoothingState();

  const sensitivities = [0.4, 0.8, 1.2, 1.8, 2.5];
  const opens: number[] = [];
  for (const s of sensitivities) {
    const { output } = analyzeAudioFrame(gentleSpeech, freqBins, SAMPLE_RATE, rest, s, 24);
    assertAllFiniteAndInRange(output, `sens=${s}`);
    opens.push(output.openY);
  }

  for (let i = 1; i < opens.length; i++) {
    assert(
      opens[i] > opens[i - 1],
      `expected openY to strictly increase with sensitivity: sens ${sensitivities[i - 1]}=${opens[i - 1].toFixed(4)} vs sens ${sensitivities[i]}=${opens[i].toFixed(4)}`
    );
  }

  // Extreme overloaded audio + out-of-range sensitivity + NaN samples must still clamp cleanly
  const overloaded = makeSineTimeDomain(1100, 12.0);
  overloaded[0] = Number.NaN;
  overloaded[1] = Number.POSITIVE_INFINITY;
  const clampedOut = analyzeAudioFrame(
    overloaded,
    freqBins,
    SAMPLE_RATE,
    { openY: 2.5, form: -9.0, funnel: 4.0, pucker: -1.0, level: Number.NaN },
    99.0,
    24
  ).output;
  assertAllFiniteAndInRange(clampedOut, 'overloaded');

  // Engine idle sampling in Node (no browser AudioContext) decays cleanly without throwing
  const engine = new Live2DLipSyncEngine();
  engine.setSensitivity(1.5);
  assert(engine.getStatus().mode === 'idle', 'engine starts idle');
  assert(engine.getStatus().sensitivity === 1.5, 'engine stores updated sensitivity');
  const idleSample = engine.sample();
  assertAllFiniteAndInRange(idleSample, 'engine-idle');
  assert(idleSample.openY === 0 && idleSample.vowel === 'REST', 'engine idle sample is REST');
  engine.dispose();

  return `opens=[${opens.map((v) => v.toFixed(3)).join(', ')}], extreme clamped ok`;
});

let failed = 0;
for (const r of results) {
  const tag = r.passed ? 'PASS' : 'FAIL';
  console.log(`[${tag}] ${r.name} — ${r.detail}`);
  if (!r.passed) failed++;
}

if (failed > 0) {
  console.error(`\n${failed}/${results.length} lip sync tests failed.`);
  process.exit(1);
} else {
  console.log(`\nAll ${results.length}/${results.length} lip sync tests passed.`);
}
