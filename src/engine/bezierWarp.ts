/**
 * Live2D 2.5D Mathematical Deformation Primitives:
 * 1. 4x4 Cubic Bezier Warp Deformer (Bernstein polynomial surface FFD)
 * 2. 1D Cubic Bezier Path Deformer (eyelids, lashes, brows, lips)
 * 3. Physics3 Coupled Multi-Stage Pendulum Chain
 */

function bernstein3(t: number): [number, number, number, number] {
  const s = 1 - t;
  const s2 = s * s;
  const t2 = t * t;
  return [s2 * s, 3 * s2 * t, 3 * s * t2, t2 * t];
}

export function evalCubicWarpDelta(
  u: number,
  v: number,
  gridDx: Float32Array | number[],
  gridDy: Float32Array | number[]
): [number, number] {
  const bu = bernstein3(u);
  const bv = bernstein3(v);
  let dx = 0;
  let dy = 0;
  for (let j = 0; j < 4; j++) {
    const wj = bv[j];
    const row = j * 4;
    for (let i = 0; i < 4; i++) {
      const w = wj * bu[i];
      dx += w * gridDx[row + i];
      dy += w * gridDy[row + i];
    }
  }
  return [dx, dy];
}

export function evalBezierPath1D(
  u: number,
  p0: number,
  p1: number,
  p2: number,
  p3: number
): number {
  const [b0, b1, b2, b3] = bernstein3(u);
  return b0 * p0 + b1 * p1 + b2 * p2 + b3 * p3;
}

export interface PendulumNodeConfig {
  length: number;
  reaction: number;
  damping: number;
  stiffness: number;
  scale: number;
}

interface PendulumNodeState {
  angle: number;
  vel: number;
  prevAngle: number;
}

export class MultiPendulumChain {
  private nodes: PendulumNodeState[];
  private configs: PendulumNodeConfig[];

  constructor(configs: PendulumNodeConfig[]) {
    this.configs = configs;
    this.nodes = configs.map(() => ({ angle: 0, vel: 0, prevAngle: 0 }));
  }

  public reset(): void {
    for (const n of this.nodes) {
      n.angle = 0;
      n.vel = 0;
      n.prevAngle = 0;
    }
  }

  public step(
    dt: number,
    targetAngle: number,
    rootImpulse: number,
    stiffnessMult = 1,
    dampingMult = 1
  ): number[] {
    const out: number[] = new Array(this.nodes.length);
    let parentAccel = rootImpulse;
    let parentAngle = targetAngle;

    for (let i = 0; i < this.nodes.length; i++) {
      const cfg = this.configs[i];
      const st = this.nodes[i];
      st.prevAngle = st.angle;

      const k = (cfg.stiffness * stiffnessMult) / Math.max(0.35, cfg.length);
      const c = cfg.damping * dampingMult;
      const force = (parentAngle - st.angle) * k + parentAccel * cfg.reaction;

      st.vel += force * dt;
      st.vel *= Math.exp(-c * dt);
      st.angle += st.vel * dt;

      if (st.angle > 1.35) {
        st.angle = 1.35;
        st.vel *= -0.2;
      } else if (st.angle < -1.35) {
        st.angle = -1.35;
        st.vel *= -0.2;
      }

      const segVel = (st.angle - st.prevAngle) / Math.max(0.001, dt);
      parentAccel = parentAccel * 0.45 + segVel * 0.95;
      parentAngle = st.angle * 0.85 + targetAngle * 0.15;

      out[i] = Math.max(-1.25, Math.min(1.25, st.angle * cfg.scale));
    }

    return out;
  }
}
