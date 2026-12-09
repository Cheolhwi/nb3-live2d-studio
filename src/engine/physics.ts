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
  private hairFrontChain = new MultiPendulumChain([
    { length: 0.82, reaction: 0.95, damping: 6.2, stiffness: 52, scale: 1.0 },
  ]);

  private hairSideChain = new MultiPendulumChain([
    { length: 0.95, reaction: 1.0, damping: 5.4, stiffness: 46, scale: 0.85 },
    { length: 1.25, reaction: 1.18, damping: 4.3, stiffness: 36, scale: 1.15 },
  ]);

  private hairBackChain = new MultiPendulumChain([
    { length: 1.15, reaction: 0.92, damping: 5.0, stiffness: 38, scale: 0.85 },
    { length: 1.45, reaction: 1.12, damping: 4.0, stiffness: 30, scale: 1.15 },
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

  private prevAngleX = 0;
  private prevAngleY = 0;
  private prevAngleZ = 0;
  private prevBodyX = 0;
  private prevBodyZ = 0;
  private prevGazeX = 0;
  private prevGazeY = 0;
  private prevEyeOpen = 1;

  private elapsed = 0;
  private blinkTimer = 2.4;
  private blinkPhase = -1;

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
    this.blinkPhase = -1;
    this.blinkTimer = 2.2;
  }

  public update(
    dtRaw: number,
    input: ParamValues,
    config: PhysicsConfig,
    allowAutoBlink: boolean
  ): ParamValues {
    const dt = Math.min(Math.max(dtRaw, 0.001), 0.05);
    this.elapsed += dt;
    const out: ParamValues = { ...input };

    // 1. Natural breathing cycle
    if (config.breathEnabled) {
      const wave = 0.5 + 0.5 * Math.sin(this.elapsed * 1.8 * config.breathSpeed);
      out.ParamBreath = Math.min(1, Math.max(0, wave * Math.min(1.4, config.breathAmp)));
    }

    // 2. Organic auto-blink with occasional cute double-blink
    if (config.autoBlink && allowAutoBlink) {
      if (this.blinkPhase < 0) {
        this.blinkTimer -= dt;
        if (this.blinkTimer <= 0) {
          this.blinkPhase = 0;
          const isDouble = Math.random() < 0.16;
          const jitter = 0.65 + Math.random() * 0.7;
          this.blinkTimer = isDouble ? 0.28 : Math.max(1.2, config.blinkInterval * jitter);
        }
      } else {
        const blinkDuration = 0.19;
        this.blinkPhase += dt / blinkDuration;
        if (this.blinkPhase >= 1) {
          this.blinkPhase = -1;
        } else {
          const p = this.blinkPhase;
          const closed =
            p < 0.36
              ? Math.sin((p / 0.36) * (Math.PI / 2))
              : Math.cos(((p - 0.36) / 0.64) * (Math.PI / 2));
          const mult = Math.max(0, 1 - closed);
          out.ParamEyeLOpen *= mult;
          out.ParamEyeROpen *= mult;
        }
      }
    }

    // 3. Coupled Multi-Stage Pendulums
    if (config.enabled) {
      const vx = (out.ParamAngleX - this.prevAngleX) / dt;
      const vy = (out.ParamAngleY - this.prevAngleY) / dt;
      const vz = (out.ParamAngleZ - this.prevAngleZ) / dt;
      const vbx = (out.ParamBodyAngleX - this.prevBodyX) / dt;
      const vbz = (out.ParamBodyAngleZ - this.prevBodyZ) / dt;
      const vgx = (out.ParamEyeBallX - this.prevGazeX) / dt;
      const vgy = (out.ParamEyeBallY - this.prevGazeY) / dt;
      const avgEyeOpen = (out.ParamEyeLOpen + out.ParamEyeROpen) * 0.5;
      const vEyeOpen = (avgEyeOpen - this.prevEyeOpen) / dt;

      const kMult = config.hairStiffness;
      const dMult = config.hairDamping;
      const clothMult = config.clothIntensity;
      const jellyMult = config.eyeJellyIntensity;

      const breeze1 = Math.sin(this.elapsed * 1.45) * 0.045 + Math.sin(this.elapsed * 2.7) * 0.015;
      const breeze2 = Math.sin(this.elapsed * 1.2 + 0.8) * 0.05;

      const headGravityTilt = (-out.ParamAngleZ / 30) * 0.72 + (-out.ParamBodyAngleZ / 15) * 0.35;
      const hairImpulse = (-vx * 0.017 - vz * 0.025 - vbz * 0.032) * 16;

      const [hf] = this.hairFrontChain.step(dt, headGravityTilt * 0.68 + breeze1 * 0.75, hairImpulse * 0.85, kMult, dMult);
      out.ParamHairFront = hf;

      const [hs1, hs2] = this.hairSideChain.step(dt, headGravityTilt + breeze1, hairImpulse * 1.15, kMult, dMult);
      out.ParamHairSide1 = hs1;
      out.ParamHairSide2 = hs2;

      const [hb1, hb2] = this.hairBackChain.step(
        dt,
        headGravityTilt * 0.92 - (out.ParamAngleX / 30) * 0.25 + breeze2,
        hairImpulse * 0.95,
        kMult,
        dMult
      );
      out.ParamHairBack1 = hb1;
      out.ParamHairBack2 = hb2;

      // Fluffy wolf ears react cheerfully to smiles & head nods
      const happyPerk = ((out.ParamEyeLSmile + out.ParamEyeRSmile) * 0.5) * 0.26;
      const earImpulse = (-vy * 0.038 + Math.abs(vz) * 0.016) * 20 * config.earBounce;
      const earTarget = ((out.ParamBreath - 0.5) * 0.14 + happyPerk) * config.earBounce;
      const [earOut] = this.kemonoEarChain.step(dt, earTarget, earImpulse, kMult, dMult);
      out.ParamKemonoEarBounce = earOut;

      // Fluffy wolf tail: gentle happy sinusoidal wag + body inertia!
      const happyRate = 1.9 + ((out.ParamEyeLSmile + out.ParamEyeRSmile) * 0.5) * 2.1;
      const happyAmp = (0.28 + ((out.ParamEyeLSmile + out.ParamEyeRSmile) * 0.5) * 0.42) * config.tailWagIntensity;
      const tailDrive = Math.sin(this.elapsed * happyRate) * happyAmp;
      const bodyGravityTilt = (-out.ParamBodyAngleZ / 12) * 0.85 + (-out.ParamBodyAngleX / 15) * 0.25;
      const bodyImpulse = (-vbx * 0.042 - vbz * 0.055 - vx * 0.008) * 18;
      const [tw1, tw2] = this.tailChain.step(
        dt,
        tailDrive + bodyGravityTilt * 0.5,
        bodyImpulse * 0.95 * config.tailWagIntensity,
        kMult * 0.92,
        dMult * 0.92
      );
      out.ParamTailWag1 = tw1;
      out.ParamTailWag2 = tw2;

      // Dangling green heart earring
      const [earringOut] = this.earringChain.step(
        dt,
        headGravityTilt * 1.1 + breeze1 * 1.3,
        hairImpulse * 1.35,
        kMult,
        dMult * 0.9
      );
      out.ParamEarringSway = earringOut;

      // Hip pouch + puppy plush keychain
      const [, bagTip] = this.bagChain.step(
        dt,
        (bodyGravityTilt * 1.15 + breeze2 * 1.1) * clothMult,
        bodyImpulse * 1.28 * clothMult,
        kMult * 0.88,
        dMult * 0.92
      );
      out.ParamBagSway = bagTip;

      // Heavier retro camera + crossbody strap
      const [camOut] = this.cameraChain.step(
        dt,
        (bodyGravityTilt * 0.8 + breeze1 * 0.5) * clothMult,
        bodyImpulse * 0.9 * clothMult,
        kMult,
        dMult
      );
      out.ParamCameraSway = camOut;

      // Eye Jelly 2D Liquid Wobble
      const jellyImpulseX = (-vgx * 0.95 - vx * 0.016 - vz * 0.018) * 18 * jellyMult;
      const jellyImpulseY = (-vgy * 0.95 + vy * 0.018 + vEyeOpen * 0.55) * 18 * jellyMult;
      const [ejX] = this.eyeJellyXChain.step(dt, 0, jellyImpulseX, 1.0, 0.85);
      const [ejY] = this.eyeJellyYChain.step(dt, 0, jellyImpulseY, 1.0, 0.85);
      out.ParamEyeJellyX = ejX;
      out.ParamEyeJellyY = ejY;

      // Outer lash micro-wiggle
      const lashImpulse = (vEyeOpen * 0.72 - vz * 0.018) * 16 * jellyMult;
      const [lashOut] = this.lashWiggleChain.step(dt, 0, lashImpulse, 1.0, 1.0);
      out.ParamLashWiggle = lashOut;
    }

    this.prevAngleX = out.ParamAngleX;
    this.prevAngleY = out.ParamAngleY;
    this.prevAngleZ = out.ParamAngleZ;
    this.prevBodyX = out.ParamBodyAngleX;
    this.prevBodyZ = out.ParamBodyAngleZ;
    this.prevGazeX = out.ParamEyeBallX;
    this.prevGazeY = out.ParamEyeBallY;
    this.prevEyeOpen = (out.ParamEyeLOpen + out.ParamEyeROpen) * 0.5;

    return out;
  }
}
