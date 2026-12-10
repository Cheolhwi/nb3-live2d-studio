import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import {
  DEFAULT_SOFT_LIMIT_RATIO,
  MAX_FORESHORTEN_SCALE,
  MIN_FORESHORTEN_SCALE,
  solveArmJointIK,
  solveTwoBoneIK2D,
  type TwoBoneIKInput,
  type TwoBoneIKOutput,
} from '../src/engine/ikSolver';
import { evaluateDeformerStates, transformPointThroughChain } from '../src/engine/deformerEvaluator';
import type { DeformerTree } from '../src/types/deformerTree';
import type { ArmJointRig, RigManifest } from '../src/types/live2d';

const DEG_TO_RAD = Math.PI / 180;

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

function assertAllFinite(out: TwoBoneIKOutput, label: string): void {
  const nums = [
    out.shoulderDeltaDeg,
    out.elbowDeltaDeg,
    out.elbowWorld[0],
    out.elbowWorld[1],
    out.wristWorld[0],
    out.wristWorld[1],
    out.upperScaleAlong,
    out.forearmScaleAlong,
    out.reachRatio,
  ];
  for (const n of nums) {
    assert(Number.isFinite(n), `${label}: non-finite output value (${n})`);
  }
}

/**
 * Independent forward-kinematics reconstruction strictly from output deltas & foreshortening scales.
 */
function reconstructFK(
  input: TwoBoneIKInput,
  out: TwoBoneIKOutput
): { elbow: [number, number]; wrist: [number, number] } {
  const upperAngle = input.restUpperAngleRad + out.shoulderDeltaDeg * DEG_TO_RAD;
  const forearmAngle =
    input.restForearmAngleRad + (out.shoulderDeltaDeg + out.elbowDeltaDeg) * DEG_TO_RAD;
  const effUpper = input.upperLen * out.upperScaleAlong;
  const effForearm = input.forearmLen * out.forearmScaleAlong;
  const elbowX = input.shoulder[0] + effUpper * Math.cos(upperAngle);
  const elbowY = input.shoulder[1] + effUpper * Math.sin(upperAngle);
  const wristX = elbowX + effForearm * Math.cos(forearmAngle);
  const wristY = elbowY + effForearm * Math.sin(forearmAngle);
  return {
    elbow: [elbowX, elbowY],
    wrist: [wristX, wristY],
  };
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

// ============================================================================
// 1. Forward-kinematics round-trip accuracy (< 1e-4 px) for reachable targets
// ============================================================================
runTest('FK round-trip accuracy (< 1e-4 px) across reachable envelope', () => {
  const configs: Array<{
    label: string;
    upperLen: number;
    forearmLen: number;
    restUpper: number;
    restForearm: number;
  }> = [
    { label: 'upper>forearm', upperLen: 242.3, forearmLen: 162.5, restUpper: 1.85, restForearm: 2.02 },
    { label: 'equal', upperLen: 150, forearmLen: 150, restUpper: 1.57, restForearm: 1.57 },
    { label: 'forearm>upper', upperLen: 120, forearmLen: 200, restUpper: 1.25, restForearm: 1.05 },
  ];

  let maxWristErr = 0;
  let maxFkElbowErr = 0;
  let maxFkWristErr = 0;
  let samples = 0;

  for (const cfg of configs) {
    const minR = Math.abs(cfg.upperLen - cfg.forearmLen);
    const maxR = (cfg.upperLen + cfg.forearmLen) * DEFAULT_SOFT_LIMIT_RATIO;
    const shoulder: [number, number] = [320, 410];

    for (const bendDirection of [1, -1] as const) {
      for (const frac of [0.05, 0.25, 0.5, 0.75, 0.96]) {
        const dist = minR + (maxR - minR) * frac;
        for (let deg = 0; deg < 360; deg += 22.5) {
          const rad = deg * DEG_TO_RAD;
          const target: [number, number] = [
            shoulder[0] + dist * Math.cos(rad),
            shoulder[1] + dist * Math.sin(rad),
          ];
          const input: TwoBoneIKInput = {
            shoulder,
            upperLen: cfg.upperLen,
            forearmLen: cfg.forearmLen,
            target,
            restUpperAngleRad: cfg.restUpper,
            restForearmAngleRad: cfg.restForearm,
            bendDirection,
          };
          const out = solveTwoBoneIK2D(input);
          assertAllFinite(out, `${cfg.label} bend=${bendDirection} deg=${deg}`);
          assert(!out.clamped, `${cfg.label}: expected unclamped at frac=${frac}, deg=${deg}`);
          assert(
            out.shoulderDeltaDeg >= -180 && out.shoulderDeltaDeg <= 180,
            `shoulderDeltaDeg out of [-180, 180]: ${out.shoulderDeltaDeg}`
          );
          assert(
            out.elbowDeltaDeg >= -180 && out.elbowDeltaDeg <= 180,
            `elbowDeltaDeg out of [-180, 180]: ${out.elbowDeltaDeg}`
          );

          const wristErr = Math.hypot(out.wristWorld[0] - target[0], out.wristWorld[1] - target[1]);
          const fk = reconstructFK(input, out);
          const fkElbowErr = Math.hypot(fk.elbow[0] - out.elbowWorld[0], fk.elbow[1] - out.elbowWorld[1]);
          const fkWristErr = Math.hypot(fk.wrist[0] - out.wristWorld[0], fk.wrist[1] - out.wristWorld[1]);

          maxWristErr = Math.max(maxWristErr, wristErr);
          maxFkElbowErr = Math.max(maxFkElbowErr, fkElbowErr);
          maxFkWristErr = Math.max(maxFkWristErr, fkWristErr);

          assert(wristErr < 1e-4, `${cfg.label}: wristErr=${wristErr} >= 1e-4`);
          assert(fkElbowErr < 1e-4, `${cfg.label}: fkElbowErr=${fkElbowErr} >= 1e-4`);
          assert(fkWristErr < 1e-4, `${cfg.label}: fkWristErr=${fkWristErr} >= 1e-4`);

          // Verify exact bone lengths
          const uLenOut = Math.hypot(out.elbowWorld[0] - shoulder[0], out.elbowWorld[1] - shoulder[1]);
          const fLenOut = Math.hypot(
            out.wristWorld[0] - out.elbowWorld[0],
            out.wristWorld[1] - out.elbowWorld[1]
          );
          assertClose(uLenOut, cfg.upperLen, 1e-4, `${cfg.label} upperLen`);
          assertClose(fLenOut, cfg.forearmLen, 1e-4, `${cfg.label} forearmLen`);
          samples++;
        }
      }
    }
  }

  return `samples=${samples}, maxWristErr=${maxWristErr.toExponential(2)}px, maxFkErr=${Math.max(maxFkElbowErr, maxFkWristErr).toExponential(2)}px`;
});

// ============================================================================
// 2. Real model rig.json rest-pose identity & deformerEvaluator FK parity
// ============================================================================
runTest('solveArmJointIK matches rig.json rest pose & deformerEvaluator FK chain', () => {
  const rigPath = resolve(process.cwd(), 'public/model/rig.json');
  const manifest = JSON.parse(readFileSync(rigPath, 'utf8')) as RigManifest;
  const W = manifest.canvasWidth;
  const H = manifest.canvasHeight;
  assert(Boolean(manifest.armJoints?.R && manifest.armJoints?.L), 'rig.json missing armJoints R/L');

  let maxRestDeltaDeg = 0;
  let maxEvalErr = 0;

  for (const side of ['R', 'L'] as const) {
    const isLeft = side === 'L';
    const joint = manifest.armJoints![side]!;
    const sh: [number, number] = [joint.shoulder[0] * W, joint.shoulder[1] * H];
    const el: [number, number] = [joint.elbow[0] * W, joint.elbow[1] * H];
    const wr: [number, number] = [joint.wrist[0] * W, joint.wrist[1] * H];

    // 2a. Rig rest arm has reachRatio ~0.997 (> 0.985 default soft limit):
    // - With softLimitRatio = 1.0, exact rest wrist yields ~0 deg deltas and exact rest joints.
    // - With default solveArmJointIK (softLimitRatio = 0.985), it soft-clamps to 0.985 * totalLen.
    const uLen = Math.hypot(el[0] - sh[0], el[1] - sh[1]);
    const fLen = Math.hypot(wr[0] - el[0], wr[1] - el[1]);
    const exactRestOut = solveTwoBoneIK2D({
      shoulder: sh,
      upperLen: uLen,
      forearmLen: fLen,
      target: wr,
      restUpperAngleRad: joint.upperAxisAngle,
      restForearmAngleRad: joint.forearmAxisAngle,
      bendDirection: isLeft ? -1 : 1,
      softLimitRatio: 1.0,
    });
    assertAllFinite(exactRestOut, `exact rest ${side}`);
    assert(!exactRestOut.clamped, `exact rest ${side} with softLimitRatio=1.0 should not be clamped`);
    assertClose(exactRestOut.shoulderDeltaDeg, 0, 1e-4, `rest ${side} shoulderDeltaDeg`);
    assertClose(exactRestOut.elbowDeltaDeg, 0, 1e-4, `rest ${side} elbowDeltaDeg`);
    assertClose(exactRestOut.elbowWorld[0], el[0], 1e-4, `rest ${side} elbowX`);
    assertClose(exactRestOut.elbowWorld[1], el[1], 1e-4, `rest ${side} elbowY`);
    assertClose(exactRestOut.wristWorld[0], wr[0], 1e-4, `rest ${side} wristX`);
    assertClose(exactRestOut.wristWorld[1], wr[1], 1e-4, `rest ${side} wristY`);
    maxRestDeltaDeg = Math.max(
      maxRestDeltaDeg,
      Math.abs(exactRestOut.shoulderDeltaDeg),
      Math.abs(exactRestOut.elbowDeltaDeg)
    );

    const softRestOut = solveArmJointIK(joint, W, H, isLeft, wr);
    assertAllFinite(softRestOut, `soft rest ${side}`);
    assert(softRestOut.clamped, `soft rest ${side} (reachRatio=${softRestOut.reachRatio.toFixed(4)}) should soft-clamp at 0.985`);
    assertClose(
      Math.hypot(softRestOut.wristWorld[0] - sh[0], softRestOut.wristWorld[1] - sh[1]),
      (uLen + fLen) * DEFAULT_SOFT_LIMIT_RATIO,
      1e-4,
      `soft rest ${side} clamped distance`
    );

    // 2b. Verify deltas plugged into deformerEvaluator RotationDeformer chain match targetWorld
    const target: [number, number] = isLeft ? [sh[0] + 150, sh[1] + 90] : [sh[0] - 150, sh[1] + 90];
    const posed = solveArmJointIK(joint, W, H, isLeft, target);
    assert(!posed.clamped, `posed ${side} should be reachable`);

    // Natural upward/outward wave bends elbow in same sign as autoRigCompiler (R: +, L: -)
    if (isLeft) {
      assert(posed.elbowDeltaDeg < 0, `left arm wave expected negative elbowDeltaDeg, got ${posed.elbowDeltaDeg}`);
    } else {
      assert(posed.elbowDeltaDeg > 0, `right arm wave expected positive elbowDeltaDeg, got ${posed.elbowDeltaDeg}`);
    }

    const miniTree: DeformerTree = {
      version: '2.0',
      deformers: [
        {
          id: 'D_upper',
          type: 'rotation',
          name: 'Upper',
          nameZh: '上臂',
          parentId: null,
          origin: sh,
          bindings: [],
        },
        {
          id: 'D_forearm',
          type: 'rotation',
          name: 'Forearm',
          nameZh: '前臂',
          parentId: 'D_upper',
          origin: el,
          bindings: [],
        },
      ],
      artMeshes: [],
    };
    const evaluated = evaluateDeformerStates(miniTree, {}, {
      D_upper: { angleDeg: posed.shoulderDeltaDeg, mode: 'override' },
      D_forearm: { angleDeg: posed.elbowDeltaDeg, mode: 'override' },
    });
    const evalElbow = transformPointThroughChain(
      el[0],
      el[1],
      ['D_upper'],
      evaluated.states,
      evaluated.nodeMap
    );
    const evalWrist = transformPointThroughChain(
      wr[0],
      wr[1],
      ['D_forearm', 'D_upper'],
      evaluated.states,
      evaluated.nodeMap
    );
    const elbowErr = Math.hypot(evalElbow.x - posed.elbowWorld[0], evalElbow.y - posed.elbowWorld[1]);
    const wristErr = Math.hypot(evalWrist.x - target[0], evalWrist.y - target[1]);
    maxEvalErr = Math.max(maxEvalErr, elbowErr, wristErr);
    assert(elbowErr < 1e-4, `${side} deformerEvaluator elbow mismatch: ${elbowErr}`);
    assert(wristErr < 1e-4, `${side} deformerEvaluator wrist mismatch: ${wristErr}`);
  }

  return `maxRestDelta=${maxRestDeltaDeg.toExponential(2)}deg, maxDeformerEvalErr=${maxEvalErr.toExponential(2)}px`;
});

// ============================================================================
// 3. Soft clamping for unreachable outer targets
// ============================================================================
runTest('Soft clamping caps unreachable outer targets & prevents straight-arm pop', () => {
  const shoulder: [number, number] = [300, 400];
  const upperLen = 180;
  const forearmLen = 140;
  const totalLen = upperLen + forearmLen;

  for (const softLimitRatio of [undefined, 0.95]) {
    const expectedRatio = softLimitRatio ?? DEFAULT_SOFT_LIMIT_RATIO;
    const expectedMaxReach = totalLen * expectedRatio;

    for (const mult of [1.0, 1.25, 3.0, 10.0]) {
      const dirRad = 0.72;
      const target: [number, number] = [
        shoulder[0] + totalLen * mult * Math.cos(dirRad),
        shoulder[1] + totalLen * mult * Math.sin(dirRad),
      ];
      const input: TwoBoneIKInput = {
        shoulder,
        upperLen,
        forearmLen,
        target,
        restUpperAngleRad: Math.PI / 2,
        restForearmAngleRad: Math.PI / 2,
        bendDirection: 1,
        softLimitRatio,
      };
      const out = solveTwoBoneIK2D(input);
      assertAllFinite(out, `outer mult=${mult} soft=${expectedRatio}`);
      assert(out.clamped, `expected clamped=true at mult=${mult}`);
      assertClose(out.reachRatio, mult, 1e-6, `reachRatio at mult=${mult}`);

      const solvedDist = Math.hypot(out.wristWorld[0] - shoulder[0], out.wristWorld[1] - shoulder[1]);
      assertClose(solvedDist, expectedMaxReach, 1e-4, `clamped wrist distance at mult=${mult}`);

      // Wrist stays on shoulder->target ray
      const expectedWristX = shoulder[0] + expectedMaxReach * Math.cos(dirRad);
      const expectedWristY = shoulder[1] + expectedMaxReach * Math.sin(dirRad);
      assertClose(out.wristWorld[0], expectedWristX, 1e-4, `ray wristX at mult=${mult}`);
      assertClose(out.wristWorld[1], expectedWristY, 1e-4, `ray wristY at mult=${mult}`);

      // Elbow retains a non-trivial bend (no 180-deg straight-arm lock)
      assert(
        Math.abs(out.elbowDeltaDeg) > 5,
        `expected non-zero elbow bend under softLimit=${expectedRatio}, got ${out.elbowDeltaDeg}`
      );

      // FK round-trip still exact
      const fk = reconstructFK(input, out);
      assertClose(fk.wrist[0], out.wristWorld[0], 1e-4, 'clamped FK wristX');
      assertClose(fk.wrist[1], out.wristWorld[1], 1e-4, 'clamped FK wristY');
    }
  }

  return 'default (0.985) and custom (0.95) soft-limit clamping verified across 1x..10x reach';
});

// ============================================================================
// 4. Inner dead-zone clamping (|L1 - L2|) and target at shoulder origin
// ============================================================================
runTest('Inner dead-zone clamping and target-at-shoulder-origin edge cases', () => {
  const shoulder: [number, number] = [250, 350];

  // 4a. Target strictly inside |upperLen - forearmLen| for both L1 > L2 and L1 < L2
  for (const [upperLen, forearmLen] of [
    [220, 140],
    [130, 210],
  ] as const) {
    const minReach = Math.abs(upperLen - forearmLen);
    const target: [number, number] = [shoulder[0] + minReach * 0.35, shoulder[1] - minReach * 0.2];
    const input: TwoBoneIKInput = {
      shoulder,
      upperLen,
      forearmLen,
      target,
      restUpperAngleRad: 1.8,
      restForearmAngleRad: 1.9,
      bendDirection: 1,
    };
    const out = solveTwoBoneIK2D(input);
    assertAllFinite(out, `inner L1=${upperLen},L2=${forearmLen}`);
    assert(out.clamped, `inner target should be clamped for L1=${upperLen}, L2=${forearmLen}`);

    const wristDist = Math.hypot(out.wristWorld[0] - shoulder[0], out.wristWorld[1] - shoulder[1]);
    assertClose(wristDist, minReach, 1e-4, `inner clamped wristDist L1=${upperLen},L2=${forearmLen}`);

    const fk = reconstructFK(input, out);
    assertClose(fk.elbow[0], out.elbowWorld[0], 1e-4, 'inner FK elbowX');
    assertClose(fk.elbow[1], out.elbowWorld[1], 1e-4, 'inner FK elbowY');
    assertClose(fk.wrist[0], out.wristWorld[0], 1e-4, 'inner FK wristX');
    assertClose(fk.wrist[1], out.wristWorld[1], 1e-4, 'inner FK wristY');
  }

  // 4b. Target at exact shoulder origin (dx=0, dy=0)
  for (const [upperLen, forearmLen, expectClamped] of [
    [200, 140, true],
    [140, 200, true],
    [160, 160, false],
  ] as const) {
    const input: TwoBoneIKInput = {
      shoulder,
      upperLen,
      forearmLen,
      target: [shoulder[0], shoulder[1]],
      restUpperAngleRad: 1.85,
      restForearmAngleRad: 2.0,
      bendDirection: 1,
    };
    const out = solveTwoBoneIK2D(input);
    assertAllFinite(out, `origin L1=${upperLen},L2=${forearmLen}`);
    assert(out.clamped === expectClamped, `origin clamped expected ${expectClamped}, got ${out.clamped}`);
    assertClose(out.reachRatio, 0, 1e-9, 'origin reachRatio');
    // Upper arm keeps rest angle (zero shoulder jump)
    assertClose(out.shoulderDeltaDeg, 0, 1e-6, `origin shoulderDeltaDeg L1=${upperLen},L2=${forearmLen}`);

    const wristDist = Math.hypot(out.wristWorld[0] - shoulder[0], out.wristWorld[1] - shoulder[1]);
    assertClose(wristDist, Math.abs(upperLen - forearmLen), 1e-4, 'origin wristDist');

    const fk = reconstructFK(input, out);
    assertClose(fk.wrist[0], out.wristWorld[0], 1e-4, 'origin FK wristX');
    assertClose(fk.wrist[1], out.wristWorld[1], 1e-4, 'origin FK wristY');
  }

  return 'inner dead-zone (L1>L2, L1<L2) and exact shoulder-origin (L1>L2, L1<L2, L1==L2) all clean';
});

// ============================================================================
// 5. Angle wrap-around [-180, 180] without 360-degree flips
// ============================================================================
runTest('Continuous sweep across +-PI branch cut has no 360-degree flips', () => {
  const shoulder: [number, number] = [400, 400];
  const upperLen = 160;
  const forearmLen = 140;
  const dist = 210;
  const restUpperAngleRad = 3.05; // ~174.8 deg, right next to +PI branch cut
  const restForearmAngleRad = -3.1; // ~-177.6 deg, across the +-PI branch cut

  let prevShoulderDeg: number | null = null;
  let maxStepShoulderJump = 0;
  const elbowDeltas: number[] = [];

  // Sweep from +150 deg across +180/-180 to +210 deg in 2-deg steps
  for (let deg = 150; deg <= 210; deg += 2) {
    const rad = deg * DEG_TO_RAD;
    const out = solveTwoBoneIK2D({
      shoulder,
      upperLen,
      forearmLen,
      target: [shoulder[0] + dist * Math.cos(rad), shoulder[1] + dist * Math.sin(rad)],
      restUpperAngleRad,
      restForearmAngleRad,
      bendDirection: 1,
    });
    assertAllFinite(out, `branch-cut deg=${deg}`);
    assert(
      out.shoulderDeltaDeg >= -180 && out.shoulderDeltaDeg <= 180,
      `shoulderDeltaDeg out of [-180,180]: ${out.shoulderDeltaDeg}`
    );
    assert(
      out.elbowDeltaDeg >= -180 && out.elbowDeltaDeg <= 180,
      `elbowDeltaDeg out of [-180,180]: ${out.elbowDeltaDeg}`
    );

    if (prevShoulderDeg !== null) {
      const jump = Math.abs(out.shoulderDeltaDeg - prevShoulderDeg);
      maxStepShoulderJump = Math.max(maxStepShoulderJump, jump);
      assert(jump < 5, `360-deg flip detected at deg=${deg}: jump=${jump} deg`);
    }
    prevShoulderDeg = out.shoulderDeltaDeg;
    elbowDeltas.push(out.elbowDeltaDeg);
  }

  // Constant target radius -> elbowDeltaDeg should remain invariant around full circle
  const elbowSpan = Math.max(...elbowDeltas) - Math.min(...elbowDeltas);
  assert(elbowSpan < 1e-6, `elbowDeltaDeg drifted across branch cut: span=${elbowSpan}`);

  // Also test extreme wrapped rest angles (+/- 6*PI)
  const extremeOut = solveTwoBoneIK2D({
    shoulder,
    upperLen,
    forearmLen,
    target: [shoulder[0] + 150, shoulder[1] + 150],
    restUpperAngleRad: 6 * Math.PI + 0.5,
    restForearmAngleRad: -8 * Math.PI + 0.7,
    bendDirection: -1,
  });
  assert(
    extremeOut.shoulderDeltaDeg >= -180 && extremeOut.shoulderDeltaDeg <= 180,
    `wrapped rest shoulderDeltaDeg out of bounds: ${extremeOut.shoulderDeltaDeg}`
  );
  assert(
    extremeOut.elbowDeltaDeg >= -180 && extremeOut.elbowDeltaDeg <= 180,
    `wrapped rest elbowDeltaDeg out of bounds: ${extremeOut.elbowDeltaDeg}`
  );

  return `maxStepJump=${maxStepShoulderJump.toFixed(2)}deg (expected ~2deg), elbowSpan=${elbowSpan.toExponential(2)}deg`;
});

// ============================================================================
// 6. Exact L/R mirror symmetry
// ============================================================================
runTest('Exact L/R mirror symmetry across reachable, clamped, and foreshortened poses', () => {
  const W = 876;
  const H = 1168;

  const rightJoint: ArmJointRig = {
    shoulder: [0.33, 0.35],
    elbow: [0.25, 0.55],
    wrist: [0.18, 0.68],
    upperAxisAngle: Math.atan2((0.55 - 0.35) * H, (0.25 - 0.33) * W),
    forearmAxisAngle: Math.atan2((0.68 - 0.55) * H, (0.18 - 0.25) * W),
    elbowRadiusPx: 60,
    wristWidthPx: 48,
  };

  const leftJoint: ArmJointRig = {
    shoulder: [1 - rightJoint.shoulder[0], rightJoint.shoulder[1]],
    elbow: [1 - rightJoint.elbow[0], rightJoint.elbow[1]],
    wrist: [1 - rightJoint.wrist[0], rightJoint.wrist[1]],
    upperAxisAngle: Math.PI - rightJoint.upperAxisAngle,
    forearmAxisAngle: Math.PI - rightJoint.forearmAxisAngle,
    elbowRadiusPx: 60,
    wristWidthPx: 48,
  };

  const testCases: Array<{ label: string; targetR: [number, number]; zDepth?: number }> = [
    { label: 'rest-ish', targetR: [158, 790] },
    { label: 'wave-up-out', targetR: [120, 320] },
    { label: 'across-chest', targetR: [430, 520] },
    { label: 'overhead', targetR: [240, 120] },
    { label: 'outer-clamped', targetR: [-300, 400] },
    { label: 'inner-clamped', targetR: [rightJoint.shoulder[0] * W - 20, rightJoint.shoulder[1] * H + 15] },
    { label: 'shoulder-origin', targetR: [rightJoint.shoulder[0] * W, rightJoint.shoulder[1] * H] },
    { label: 'toward-camera-z0.75', targetR: [210, 530], zDepth: 0.75 },
    { label: 'away-camera-z-0.6', targetR: [190, 490], zDepth: -0.6 },
  ];

  let maxSymErr = 0;

  for (const tc of testCases) {
    const targetL: [number, number] = [W - tc.targetR[0], tc.targetR[1]];
    const outR = solveArmJointIK(rightJoint, W, H, false, tc.targetR, tc.zDepth);
    const outL = solveArmJointIK(leftJoint, W, H, true, targetL, tc.zDepth);

    assert(outR.clamped === outL.clamped, `${tc.label}: clamped mismatch R=${outR.clamped} L=${outL.clamped}`);
    assertClose(outL.reachRatio, outR.reachRatio, 1e-9, `${tc.label} reachRatio`);
    assertClose(outL.upperScaleAlong, outR.upperScaleAlong, 1e-9, `${tc.label} upperScaleAlong`);
    assertClose(outL.forearmScaleAlong, outR.forearmScaleAlong, 1e-9, `${tc.label} forearmScaleAlong`);

    assertClose(outL.shoulderDeltaDeg, -outR.shoulderDeltaDeg, 1e-6, `${tc.label} shoulderDeltaDeg`);
    assertClose(outL.elbowDeltaDeg, -outR.elbowDeltaDeg, 1e-6, `${tc.label} elbowDeltaDeg`);

    assertClose(outL.elbowWorld[0], W - outR.elbowWorld[0], 1e-6, `${tc.label} elbowWorld.x`);
    assertClose(outL.elbowWorld[1], outR.elbowWorld[1], 1e-6, `${tc.label} elbowWorld.y`);
    assertClose(outL.wristWorld[0], W - outR.wristWorld[0], 1e-6, `${tc.label} wristWorld.x`);
    assertClose(outL.wristWorld[1], outR.wristWorld[1], 1e-6, `${tc.label} wristWorld.y`);

    maxSymErr = Math.max(
      maxSymErr,
      Math.abs(outL.shoulderDeltaDeg + outR.shoulderDeltaDeg),
      Math.abs(outL.elbowDeltaDeg + outR.elbowDeltaDeg),
      Math.abs(outL.elbowWorld[0] - (W - outR.elbowWorld[0])),
      Math.abs(outL.wristWorld[0] - (W - outR.wristWorld[0]))
    );
  }

  return `cases=${testCases.length}, maxSymmetryErr=${maxSymErr.toExponential(2)}`;
});

// ============================================================================
// 7. 2.5D axial foreshortening bounds [0.58, 1.0], monotonicity & FK consistency
// ============================================================================
runTest('2.5D axial foreshortening stays in [0.58, 1.0], monotonic, and FK-consistent', () => {
  const shoulder: [number, number] = [300, 400];
  const upperLen = 200;
  const forearmLen = 160;
  const target: [number, number] = [210, 520]; // distance = 150 (reachable even at 0.58 foreshortening)

  const baseInput: TwoBoneIKInput = {
    shoulder,
    upperLen,
    forearmLen,
    target,
    restUpperAngleRad: 1.85,
    restForearmAngleRad: 2.0,
    bendDirection: 1,
  };

  // Undefined and 0 -> exact 1.0
  const outUndef = solveTwoBoneIK2D(baseInput);
  const outZero = solveTwoBoneIK2D({ ...baseInput, zDepthHint: 0 });
  assertClose(outUndef.upperScaleAlong, 1.0, 1e-12, 'undef upperScaleAlong');
  assertClose(outUndef.forearmScaleAlong, 1.0, 1e-12, 'undef forearmScaleAlong');
  assertClose(outZero.upperScaleAlong, 1.0, 1e-12, 'zero upperScaleAlong');
  assertClose(outZero.forearmScaleAlong, 1.0, 1e-12, 'zero forearmScaleAlong');

  // Monotonic decrease for z in [0, 1], symmetry between +z and -z, and FK round-trip
  let prevUpper = 1.0;
  let prevForearm = 1.0;
  for (const z of [0.2, 0.5, 0.8, 1.0]) {
    const outPos = solveTwoBoneIK2D({ ...baseInput, zDepthHint: z });
    const outNeg = solveTwoBoneIK2D({ ...baseInput, zDepthHint: -z });
    assertAllFinite(outPos, `z=${z}`);
    assertAllFinite(outNeg, `z=${-z}`);

    assert(
      outPos.upperScaleAlong >= MIN_FORESHORTEN_SCALE && outPos.upperScaleAlong <= MAX_FORESHORTEN_SCALE,
      `upperScaleAlong out of [0.58, 1.0] at z=${z}: ${outPos.upperScaleAlong}`
    );
    assert(
      outPos.forearmScaleAlong >= MIN_FORESHORTEN_SCALE && outPos.forearmScaleAlong <= MAX_FORESHORTEN_SCALE,
      `forearmScaleAlong out of [0.58, 1.0] at z=${z}: ${outPos.forearmScaleAlong}`
    );
    assert(outPos.upperScaleAlong < prevUpper, `upperScaleAlong not decreasing at z=${z}`);
    assert(outPos.forearmScaleAlong < prevForearm, `forearmScaleAlong not decreasing at z=${z}`);
    assert(
      outPos.forearmScaleAlong <= outPos.upperScaleAlong,
      `expected forearmScaleAlong <= upperScaleAlong at z=${z}`
    );

    assertClose(outPos.upperScaleAlong, outNeg.upperScaleAlong, 1e-12, `z symmetry upper (${z})`);
    assertClose(outPos.forearmScaleAlong, outNeg.forearmScaleAlong, 1e-12, `z symmetry forearm (${z})`);

    const fk = reconstructFK({ ...baseInput, zDepthHint: z }, outPos);
    assertClose(fk.elbow[0], outPos.elbowWorld[0], 1e-4, `z=${z} FK elbowX`);
    assertClose(fk.elbow[1], outPos.elbowWorld[1], 1e-4, `z=${z} FK elbowY`);
    assertClose(fk.wrist[0], outPos.wristWorld[0], 1e-4, `z=${z} FK wristX`);
    assertClose(fk.wrist[1], outPos.wristWorld[1], 1e-4, `z=${z} FK wristY`);
    assert(!outPos.clamped, `z=${z} target should still be reachable`);
    assertClose(outPos.wristWorld[0], target[0], 1e-4, `z=${z} wristX`);
    assertClose(outPos.wristWorld[1], target[1], 1e-4, `z=${z} wristY`);

    prevUpper = outPos.upperScaleAlong;
    prevForearm = outPos.forearmScaleAlong;
  }

  // Extreme / non-finite zDepthHint values stay strictly clamped in [0.58, 1.0]
  for (const extremeZ of [-10, -2.5, 2.5, 100, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
    const out = solveTwoBoneIK2D({ ...baseInput, zDepthHint: extremeZ });
    assertAllFinite(out, `extreme z=${extremeZ}`);
    assert(
      out.upperScaleAlong >= MIN_FORESHORTEN_SCALE && out.upperScaleAlong <= MAX_FORESHORTEN_SCALE,
      `upperScaleAlong out of [0.58, 1.0] at z=${extremeZ}: ${out.upperScaleAlong}`
    );
    assert(
      out.forearmScaleAlong >= MIN_FORESHORTEN_SCALE && out.forearmScaleAlong <= MAX_FORESHORTEN_SCALE,
      `forearmScaleAlong out of [0.58, 1.0] at z=${extremeZ}: ${out.forearmScaleAlong}`
    );
  }

  const outAtOne = solveTwoBoneIK2D({ ...baseInput, zDepthHint: 1.0 });
  assertClose(outAtOne.forearmScaleAlong, MIN_FORESHORTEN_SCALE, 1e-6, 'forearmScaleAlong at z=1 hits 0.58');

  return `z=1 scales=(upper=${outAtOne.upperScaleAlong.toFixed(4)}, forearm=${outAtOne.forearmScaleAlong.toFixed(4)})`;
});

// ============================================================================
// 8. Degenerate bone lengths & malformed inputs remain finite
// ============================================================================
runTest('Degenerate bone lengths and extreme softLimitRatio produce finite results', () => {
  const cases: TwoBoneIKInput[] = [
    {
      shoulder: [100, 100],
      upperLen: 0,
      forearmLen: 100,
      target: [150, 150],
      restUpperAngleRad: 0,
      restForearmAngleRad: 0,
      bendDirection: 1,
    },
    {
      shoulder: [100, 100],
      upperLen: 0,
      forearmLen: 0,
      target: [100, 100],
      restUpperAngleRad: 1,
      restForearmAngleRad: 1,
      bendDirection: -1,
    },
    {
      shoulder: [100, 100],
      upperLen: 200,
      forearmLen: 10,
      target: [280, 100],
      restUpperAngleRad: 0,
      restForearmAngleRad: 0,
      bendDirection: 1,
      softLimitRatio: 0.5, // totalLen*0.5 < |L1-L2|, must still remain valid and finite
    },
  ];

  for (let i = 0; i < cases.length; i++) {
    const out = solveTwoBoneIK2D(cases[i]);
    assertAllFinite(out, `degenerate case #${i}`);
    assert(
      out.shoulderDeltaDeg >= -180 && out.shoulderDeltaDeg <= 180,
      `degenerate case #${i} shoulderDeltaDeg out of range`
    );
    assert(
      out.elbowDeltaDeg >= -180 && out.elbowDeltaDeg <= 180,
      `degenerate case #${i} elbowDeltaDeg out of range`
    );
  }

  return `${cases.length} degenerate edge cases produced finite, bounded outputs`;
});

// ============================================================================
// Summary
// ============================================================================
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
