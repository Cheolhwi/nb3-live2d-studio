import type { ParamValues, PhysicsConfig } from '../types/live2d';
import { MultiPendulumChain } from './bezierWarp';

/**
 * Coupled Physics3 Simulation tuned for the 43-part Mint Kemono character:
 * - Hair (bangs, 2-stage side curls + tied tufts, 2-stage back hair)
 * - Fluffy Wolf Ears spring (reactive to smiles + head nods)
 * - 2-stage Fluffy Wolf Tail gentle wag + body inertia
 * - Lightweight Heart Earring dangle
 * - 2-stage Hip Pouch & Puppy Plush pendulum
 * - Heavier Retro Camera & Crossbody Strap pendulum
 * - 2D Eye Jelly highlights + outer eyelash micro-wiggle
 */
export class Live2DPhysicsEngine {
  // Cascading Live2D master hair physics hierarchy (Front fast/short -> Side mid -> Back heavy/long,
  // with strictly monotonically decreasing tip reaction so head shakes produce one unified wave)
  private hairFrontChain = new MultiPendulumChain([
    { length: 0.55, reaction: 1.05, damping: 6.6, stiffness: 58, scale: 1.0 },
  ]);

  private hairSideChain = new MultiPendulumChain([
    { length: 0.80, reaction: 0.95, damping: 5.6, stiffness: 46, scale: 0.85 },
    { length: 0.98, reaction: 0.88, damping: 4.8, stiffness: 36, scale: 1.12 },
  ]);

  private hairBackChain = new MultiPendulumChain([
    { length: 1.12, reaction: 0.85, damping: 5.0, stiffness: 38, scale: 0.85 },
    { length: 1.40, reaction: 0.76, damping: 4.3, stiffness: 30, scale: 1.12 },
  ]);

  private kemonoEarChain = new MultiPendulumChain([
    { length: 0.58, reaction: 1.35, damping: 4.8, stiffness: 82, scale: 1.05 },
  ]);

  private tailChain = new MultiPendulumChain([
    { length: 1.25, reaction: 1.05, damping: 4.2, stiffness: 34, scale: 0.9 },
    { length: 1.55, reaction: 1.32, damping: 3.4, stiffness: 26, scale: 1.2 },
  ]);

  private earringChain = new MultiPendulumChain([
    { length: 0.52, reaction: 1.65, damping: 3.4, stiffness: 76, scale: 1.2 },
  ]);

  private bagChain = new MultiPendulumChain([
    { length: 1.2, reaction: 1.1, damping: 4.1, stiffness: 34, scale: 0.9 },
    { length: 1.4, reaction: 1.35, damping: 3.2, stiffness: 28, scale: 1.18 },
  ]);

  private cameraChain = new MultiPendulumChain([
    { length: 1.45, reaction: 0.88, damping: 5.2, stiffness: 40, scale: 0.95 },
  ]);

  private eyeJellyXChain = new MultiPendulumChain([
    { length: 0.55, reaction: 1.35, damping: 4.2, stiffness: 95, scale: 1.0 },
  ]);

  private eyeJellyYChain = new MultiPendulumChain([
    { length: 0.55, reaction: 1.45, damping: 4.0, stiffness: 98, scale: 1.0 },
  ]);

  private lashWiggleChain = new MultiPendulumChain([
    { length: 0.45, reaction: 1.5, damping: 5.8, stiffness: 120, scale: 1.0 },
  ]);

  // Lightweight spring-damper wrist pendulums driven by forearm + upper-arm angular velocity
  private handLChain = new MultiPendulumChain([
    { length: 0.50, reaction: 1.15, damping: 7.2, stiffness: 78, scale: 1.0 },
  ]);

  private handRChain = new MultiPendulumChain([
    { length: 0.50, reaction: 1.15, damping: 7.2, stiffness: 78, scale: 1.0 },
  ]);

  private prevAngleX = 0;
  private prevAngleY = 0;
  private prevAngleZ = 0;
  private prevBodyX = 0;
  private prevBodyZ = 0;
  private prevBodyOffsetY = 0;
  private prevGazeX = 0;
  private prevGazeY = 0;
  private prevEyeOpen = 1;
  private prevArmL = 0;
  private prevArmR = 0;
  private prevArmLBend = 0;
  private prevArmRBend = 0;

  private elapsed = 0;
  private blinkTimer = 2.4;
  private blinkPhase = -1;
  private autoBreathWeight = 1;

  public reset(): void {
    this.hairFrontChain.reset();
    this.hairSideChain.reset();
    this.hairBackChain.reset();
    this.kemonoEarChain.reset();
    this.tailChain.reset();
    this.earringChain.reset();
    this.bagChain.reset();
    this.cameraChain.reset();
    this.eyeJellyXChain.reset();
    this.eyeJellyYChain.reset();
    this.lashWiggleChain.reset();
    this.handLChain.reset();
    this.handRChain.reset();
    this.prevBodyOffsetY = 0;
    this.prevArmL = 0;
    this.prevArmR = 0;
    this.prevArmLBend = 0;
    this.prevArmRBend = 0;
    this.blinkPhase = -1;
    this.blinkTimer = 2.2;
    this.autoBreathWeight = 1;
  }

  public update(
    dtRaw: number,
    input: ParamValues,
    config: PhysicsConfig,
    allowAutoBlink: boolean,
    allowAutoBreath = true,
    allowMicroIdlePose = true
  ): ParamValues {
    const dt = Math.min(Math.max(dtRaw, 0.001), 0.05);
    this.elapsed += dt;
    const out: ParamValues = { ...input };

    // 1. Official Live2D CubismBreath (5 mutually incommensurate periods so idle never looks frozen or repetitive)
    const targetBreathWeight = config.breathEnabled && allowAutoBreath ? 1 : 0;
    const breathAlpha = 1 - Math.exp(-10 * dt);
    this.autoBreathWeight += (targetBreathWeight - this.autoBreathWeight) * breathAlpha;
    if (config.breathEnabled && this.autoBreathWeight > 0.001) {
      const t = this.elapsed * config.breathSpeed;
      const amp = Math.min(1.4, config.breathAmp);
      const TWO_PI = Math.PI * 2;
      const breathWave = 0.5 + 0.5 * Math.sin((TWO_PI * t) / 3.2345);
      const idleBreath = Math.min(1, Math.max(0, breathWave * amp));
      out.ParamBreath = out.ParamBreath + (idleBreath - out.ParamBreath) * this.autoBreathWeight;

      if (allowMicroIdlePose) {
        const w = this.autoBreathWeight * Math.min(1.2, amp);
        out.ParamAngleX = Math.max(-30, Math.min(30, out.ParamAngleX + Math.sin((TWO_PI * t) / 6.5345) * 1.4 * w));
        out.ParamAngleY = Math.max(-30, Math.min(30, out.ParamAngleY + Math.sin((TWO_PI * t) / 3.5345) * 0.9 * w));
        out.ParamAngleZ = Math.max(-30, Math.min(30, out.ParamAngleZ + Math.sin((TWO_PI * t) / 5.5345) * 1.2 * w));
        out.ParamBodyAngleX = Math.max(-15, Math.min(15, out.ParamBodyAngleX + Math.sin((TWO_PI * t) / 15.5345) * 0.7 * w));
      }
    }

    // 2. Official Live2D CubismEyeBlink 3-phase curve (brisk close 0.10s -> crisp hold 0.05s -> slower open 0.15s)
    if (config.autoBlink && allowAutoBlink) {
      if (this.blinkPhase < 0) {
        this.blinkTimer -= dt;
        if (this.blinkTimer <= 0) {
          this.blinkPhase = 0;
          const isDouble = Math.random() < 0.16;
          const jitter = 0.65 + Math.random() * 0.7;
          this.blinkTimer = isDouble ? 0.34 : Math.max(1.4, config.blinkInterval * jitter);
        }
      } else {
        const blinkDuration = 0.30;
        this.blinkPhase += dt / blinkDuration;
        if (this.blinkPhase >= 1) {
          this.blinkPhase = -1;
        } else {
          const p = this.blinkPhase;
          let mult = 1;
          if (p < 0.33) {
            // Brisk Flat-S close (~100ms)
            const u = p / 0.33;
            mult = 1 - u * u * (3 - 2 * u);
          } else if (p < 0.50) {
            // Crisp closed hold (~50ms) so eye_closed cleanly registers without flicker
            mult = 0;
          } else {
            // 1.5x slower cushioned reopen (~150ms)
            const u = (p - 0.50) / 0.50;
            mult = u * u * (3 - 2 * u);
          }
          out.ParamEyeLOpen *= mult;
          out.ParamEyeROpen *= mult;
        }
      }
    }

    // 3. Coupled Multi-Stage Pendulums
    const curBodyOffsetY = Number.isFinite(out.ParamBodyOffsetY) ? out.ParamBodyOffsetY : 0;
    const curArmL = Number.isFinite(out.ParamArmL) ? out.ParamArmL : 0;
    const curArmR = Number.isFinite(out.ParamArmR) ? out.ParamArmR : 0;
    const curArmLBend = Number.isFinite(out.ParamArmLBend) ? out.ParamArmLBend : 0;
    const curArmRBend = Number.isFinite(out.ParamArmRBend) ? out.ParamArmRBend : 0;
    if (config.enabled) {
      const vx = (out.ParamAngleX - this.prevAngleX) / dt;
      const vy = (out.ParamAngleY - this.prevAngleY) / dt;
      const vz = (out.ParamAngleZ - this.prevAngleZ) / dt;
      const vbx = (out.ParamBodyAngleX - this.prevBodyX) / dt;
      const vbz = (out.ParamBodyAngleZ - this.prevBodyZ) / dt;
      const vBodyY = Math.max(-18, Math.min(18, (curBodyOffsetY - this.prevBodyOffsetY) / dt));
      const vgx = (out.ParamEyeBallX - this.prevGazeX) / dt;
      const vgy = (out.ParamEyeBallY - this.prevGazeY) / dt;
      const avgEyeOpen = (out.ParamEyeLOpen + out.ParamEyeROpen) * 0.5;
      const vEyeOpen = (avgEyeOpen - this.prevEyeOpen) / dt;

      const kMult = config.hairStiffness;
      const dMult = config.hairDamping;
      const clothMult = config.clothIntensity;
      const jellyMult = config.eyeJellyIntensity;

      // Phase-locked ambient breeze across Front (0) -> Side (-0.35 rad) -> Back (-0.75 rad)
      const breezeFront = Math.sin(this.elapsed * 1.42) * 0.042 + Math.sin(this.elapsed * 2.65) * 0.012;
      const breezeSide = Math.sin(this.elapsed * 1.42 - 0.35) * 0.046 + Math.sin(this.elapsed * 2.65 - 0.35) * 0.014;
      const breezeBack = Math.sin(this.elapsed * 1.42 - 0.75) * 0.048 + Math.sin(this.elapsed * 2.65 - 0.75) * 0.014;

      const headGravityTilt = (-out.ParamAngleZ / 30) * 0.72 + (-out.ParamBodyAngleZ / 15) * 0.35;
      const backHairGravityTilt = (-out.ParamAngleZ / 30) * 0.68 + (-out.ParamBodyAngleZ / 15) * 0.32;
      const hairVerticalFlutter = Math.max(-6, Math.min(6, vBodyY * 0.45));
      const hairFrontImpulse = (-vx * 0.016 - vz * 0.024 - vbz * 0.026) * 15 + hairVerticalFlutter * 0.8;
      const hairSideImpulse = (-vx * 0.017 - vbx * 0.018 - vz * 0.024 - vbz * 0.030) * 16 + hairVerticalFlutter;
      const backHairImpulse = (-vx * 0.016 - vbx * 0.034 - vz * 0.024 - vbz * 0.030) * 15.5 + hairVerticalFlutter * 0.85;

      // Soft tanh saturation prevents flat-clipping snaps on rapid head shakes while staying strictly inside [-1.15, 1.15]
      const clampPhys = (v: number): number =>
        Number.isFinite(v) ? Math.tanh(v / 1.12) * 1.12 : 0;

      const [hf] = this.hairFrontChain.step(dt, headGravityTilt * 0.68 + breezeFront * 0.75, hairFrontImpulse * 0.85, kMult, dMult);
      out.ParamHairFront = clampPhys(hf);

      const [hs1, hs2] = this.hairSideChain.step(dt, headGravityTilt + breezeSide, hairSideImpulse * 1.05, kMult, dMult);
      out.ParamHairSide1 = clampPhys(hs1);
      out.ParamHairSide2 = clampPhys(hs2);

      // Static AngleX counter-parallax lives strictly in webglRenderer.ts — never fight hairSide's rest center in physics!
      const [hb1, hb2] = this.hairBackChain.step(
        dt,
        backHairGravityTilt + breezeBack,
        backHairImpulse * 0.92,
        kMult,
        dMult
      );
      out.ParamHairBack1 = clampPhys(hb1);
      out.ParamHairBack2 = clampPhys(hb2);

      // Fluffy wolf ears react cheerfully to smiles, head nods & vertical bounce
      const happyPerk = ((out.ParamEyeLSmile + out.ParamEyeRSmile) * 0.5) * 0.26;
      const earImpulse = (-vy * 0.038 + Math.abs(vz) * 0.016) * 20 * config.earBounce - vBodyY * 1.9 * config.earBounce;
      const earTarget = ((out.ParamBreath - 0.5) * 0.14 + happyPerk) * config.earBounce;
      const [earOut] = this.kemonoEarChain.step(dt, earTarget, earImpulse, kMult, dMult);
      out.ParamKemonoEarBounce = clampPhys(earOut);

      // Fluffy wolf tail: gentle happy sinusoidal wag + body inertia!
      const happyRate = 1.9 + ((out.ParamEyeLSmile + out.ParamEyeRSmile) * 0.5) * 2.1;
      const happyAmp = (0.28 + ((out.ParamEyeLSmile + out.ParamEyeRSmile) * 0.5) * 0.42) * config.tailWagIntensity;
      const tailDrive = Math.sin(this.elapsed * happyRate) * happyAmp;
      const bodyGravityTilt = (-out.ParamBodyAngleZ / 12) * 0.85 + (-out.ParamBodyAngleX / 15) * 0.25;
      const bodyImpulse = (-vbx * 0.042 - vbz * 0.055 - vx * 0.008) * 18;
      const tailImpulse = bodyImpulse - vBodyY * 1.5;
      const [tw1, tw2] = this.tailChain.step(
        dt,
        tailDrive + bodyGravityTilt * 0.5,
        tailImpulse * 0.95 * config.tailWagIntensity,
        kMult * 0.92,
        dMult * 0.92
      );
      out.ParamTailWag1 = clampPhys(tw1);
      out.ParamTailWag2 = clampPhys(tw2);

      // Dangling green heart earring
      const [earringOut] = this.earringChain.step(
        dt,
        headGravityTilt * 1.1 + breezeSide * 1.3,
        hairSideImpulse * 1.35,
        kMult,
        dMult * 0.9
      );
      out.ParamEarringSway = clampPhys(earringOut);

      // Hip pouch + puppy plush keychain & retro camera react to vertical body bounce
      const propBodyImpulse = bodyImpulse - vBodyY * 1.3;
      const [, bagTip] = this.bagChain.step(
        dt,
        (bodyGravityTilt * 1.15 + breezeBack * 1.1) * clothMult,
        propBodyImpulse * 1.28 * clothMult,
        kMult * 0.88,
        dMult * 0.92
      );
      out.ParamBagSway = clampPhys(bagTip);

      // Heavier retro camera + crossbody strap
      const [camOut] = this.cameraChain.step(
        dt,
        (bodyGravityTilt * 0.8 + breezeFront * 0.5) * clothMult,
        propBodyImpulse * 0.9 * clothMult,
        kMult,
        dMult
      );
      out.ParamCameraSway = clampPhys(camOut);

      // Eye Jelly 2D Liquid Wobble
      const jellyImpulseX = (-vgx * 0.95 - vx * 0.016 - vz * 0.018) * 18 * jellyMult;
      const jellyImpulseY = (-vgy * 0.95 + vy * 0.018 + vEyeOpen * 0.55) * 18 * jellyMult - vBodyY * 2.4 * jellyMult;
      const [ejX] = this.eyeJellyXChain.step(dt, 0, jellyImpulseX, 1.0, 0.85);
      const [ejY] = this.eyeJellyYChain.step(dt, 0, jellyImpulseY, 1.0, 0.85);
      out.ParamEyeJellyX = clampPhys(ejX);
      out.ParamEyeJellyY = clampPhys(ejY);

      // Outer lash micro-wiggle
      const lashImpulse = (vEyeOpen * 0.72 - vz * 0.018) * 16 * jellyMult;
      const [lashOut] = this.lashWiggleChain.step(dt, 0, lashImpulse, 1.0, 1.0);
      out.ParamLashWiggle = clampPhys(lashOut);

      // Wrist-lag spring-damper pendulums driven by shoulder + elbow angular velocity (~8-16 deg trailing follow-through)
      const clampHand = (v: number): number => (Number.isFinite(v) ? Math.tanh(v) : 0);
      const vArmL = Math.max(-12, Math.min(12, (curArmL - this.prevArmL) / dt));
      const vArmR = Math.max(-12, Math.min(12, (curArmR - this.prevArmR) / dt));
      const vArmLBend = Math.max(-12, Math.min(12, (curArmLBend - this.prevArmLBend) / dt));
      const vArmRBend = Math.max(-12, Math.min(12, (curArmRBend - this.prevArmRBend) / dt));
      const omegaL = Math.max(-12, Math.min(12, vArmLBend * 1.98 + vArmL * 1.12));
      const omegaR = Math.max(-12, Math.min(12, vArmRBend * 1.98 + vArmR * 1.12));
      const [handLOut] = this.handLChain.step(dt, 0, -omegaL * 42, 1.0, 1.0);
      const [handROut] = this.handRChain.step(dt, 0, -omegaR * 42, 1.0, 1.0);
      out.ParamHandLSwing = clampHand(handLOut);
      out.ParamHandRSwing = clampHand(handROut);
    }

    this.prevAngleX = out.ParamAngleX;
    this.prevAngleY = out.ParamAngleY;
    this.prevAngleZ = out.ParamAngleZ;
    this.prevBodyX = out.ParamBodyAngleX;
    this.prevBodyZ = out.ParamBodyAngleZ;
    this.prevBodyOffsetY = curBodyOffsetY;
    this.prevGazeX = out.ParamEyeBallX;
    this.prevGazeY = out.ParamEyeBallY;
    this.prevEyeOpen = (out.ParamEyeLOpen + out.ParamEyeROpen) * 0.5;
    this.prevArmL = curArmL;
    this.prevArmR = curArmR;
    this.prevArmLBend = curArmLBend;
    this.prevArmRBend = curArmRBend;

    return out;
  }
}
