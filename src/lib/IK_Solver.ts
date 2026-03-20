/**
 * IK_Solver.ts
 * Jacobian Damped Least Squares (DLS) inverse kinematics solver for SO-101.
 * Uses ROS convention: Z-up, X-forward.
 */

import * as THREE from 'three';

// SO-101 DH parameters: [a, alpha, d, thetaOffset]
// Based on LeRobot SO-101 6-DOF arm geometry
export const SO101_DH: Array<[number, number, number, number]> = [
  [0,      Math.PI / 2,  0.089,  0],          // Joint 1: base rotation
  [0.135,  0,            0,      0],           // Joint 2: shoulder
  [0.147,  0,            0,      0],           // Joint 3: elbow
  [0,      Math.PI / 2,  0,      0],           // Joint 4: wrist pitch
  [0,     -Math.PI / 2,  0.1,    0],           // Joint 5: wrist roll
  [0,      0,            0.065,  0],           // Joint 6: tool
];

export const SO101_JOINT_LIMITS: Array<[number, number]> = [
  [-Math.PI,      Math.PI],       // Joint 1
  [-Math.PI / 2,  Math.PI / 2],   // Joint 2
  [-Math.PI / 2,  Math.PI / 2],   // Joint 3
  [-Math.PI,      Math.PI],       // Joint 4
  [-Math.PI,      Math.PI],       // Joint 5
  [-Math.PI / 2,  Math.PI / 2],   // Joint 6 (gripper)
];

export const NUM_JOINTS = 6;
const EPSILON = 1e-4;   // perturbation for numerical Jacobian
const LAMBDA = 0.1;     // damping factor
const MAX_ITER = 60;
const POS_THRESHOLD = 1e-3;

/**
 * Build a single DH transform matrix.
 */
function dhTransform(a: number, alpha: number, d: number, theta: number): THREE.Matrix4 {
  const ca = Math.cos(alpha);
  const sa = Math.sin(alpha);
  const ct = Math.cos(theta);
  const st = Math.sin(theta);

  return new THREE.Matrix4().set(
    ct,  -st * ca,  st * sa,   a * ct,
    st,   ct * ca, -ct * sa,   a * st,
    0,    sa,       ca,        d,
    0,    0,        0,         1,
  );
}

/**
 * Forward kinematics: returns world-frame transform for each joint frame.
 * frames[0] = base, frames[6] = end-effector.
 */
export function forwardKinematics(q: number[]): THREE.Matrix4[] {
  const frames: THREE.Matrix4[] = [new THREE.Matrix4()]; // identity base
  let T = new THREE.Matrix4();

  for (let i = 0; i < NUM_JOINTS; i++) {
    const [a, alpha, d, offset] = SO101_DH[i];
    const Ti = dhTransform(a, alpha, d, q[i] + offset);
    T = new THREE.Matrix4().multiplyMatrices(T, Ti);
    frames.push(T.clone());
  }
  return frames;
}

/**
 * Extract end-effector position from FK frames.
 */
export function getEndEffectorPosition(q: number[]): THREE.Vector3 {
  const frames = forwardKinematics(q);
  const ee = frames[NUM_JOINTS];
  return new THREE.Vector3(
    ee.elements[12],
    ee.elements[13],
    ee.elements[14],
  );
}

/**
 * Compute 3×N Jacobian numerically (position only).
 */
function computeJacobian(q: number[]): number[][] {
  const pCurrent = getEndEffectorPosition(q);
  // J[row][col]: row = xyz (0-2), col = joint (0-5)
  const J: number[][] = [
    new Array(NUM_JOINTS).fill(0),
    new Array(NUM_JOINTS).fill(0),
    new Array(NUM_JOINTS).fill(0),
  ];

  for (let j = 0; j < NUM_JOINTS; j++) {
    const qPerturbed = [...q];
    qPerturbed[j] += EPSILON;
    const pPerturbed = getEndEffectorPosition(qPerturbed);
    J[0][j] = (pPerturbed.x - pCurrent.x) / EPSILON;
    J[1][j] = (pPerturbed.y - pCurrent.y) / EPSILON;
    J[2][j] = (pPerturbed.z - pCurrent.z) / EPSILON;
  }
  return J;
}

/**
 * Damped Least Squares solve: Δq = Jᵀ(JJᵀ + λ²I)⁻¹ Δp
 * Returns Δq vector of length N.
 */
function dampedLeastSquares(J: number[][], dp: THREE.Vector3): number[] {
  const N = NUM_JOINTS;
  const M = 3; // position DOF

  // JJᵀ  (3×3)
  const JJT: number[][] = Array.from({ length: M }, () => new Array(M).fill(0));
  for (let r = 0; r < M; r++) {
    for (let c = 0; c < M; c++) {
      for (let k = 0; k < N; k++) {
        JJT[r][c] += J[r][k] * J[c][k];
      }
    }
  }

  // (JJᵀ + λ²I)
  const lambda2 = LAMBDA * LAMBDA;
  for (let i = 0; i < M; i++) JJT[i][i] += lambda2;

  // Invert 3×3 analytically
  const inv = invert3x3(JJT);

  // (JJᵀ + λ²I)⁻¹ Δp
  const dpArr = [dp.x, dp.y, dp.z];
  const invDp = [0, 0, 0];
  for (let r = 0; r < M; r++) {
    for (let c = 0; c < M; c++) {
      invDp[r] += inv[r][c] * dpArr[c];
    }
  }

  // Jᵀ * invDp
  const dq: number[] = new Array(N).fill(0);
  for (let j = 0; j < N; j++) {
    for (let r = 0; r < M; r++) {
      dq[j] += J[r][j] * invDp[r];
    }
  }
  return dq;
}

/** Analytical 3×3 matrix inverse. */
function invert3x3(m: number[][]): number[][] {
  const [
    [a, b, c],
    [d, e, f],
    [g, h, ii],
  ] = m;

  const det =
    a * (e * ii - f * h) -
    b * (d * ii - f * g) +
    c * (d * h - e * g);

  const inv = 1 / det;
  return [
    [(e * ii - f * h) * inv, (c * h - b * ii) * inv, (b * f - c * e) * inv],
    [(f * g - d * ii) * inv, (a * ii - c * g) * inv, (c * d - a * f) * inv],
    [(d * h - e * g) * inv, (b * g - a * h) * inv, (a * e - b * d) * inv],
  ];
}

/** Clamp a joint angle to its physical limits. */
function clampJoint(q: number, jointIdx: number): number {
  const [lo, hi] = SO101_JOINT_LIMITS[jointIdx];
  return Math.max(lo, Math.min(hi, q));
}

export interface IKResult {
  q: number[];
  converged: boolean;
  iterations: number;
  error: number;
  velocities: number[];   // Δq/step — used for singularity detection
  nearSingularity: boolean;
}

/**
 * Run the DLS IK solver.
 * @param qInit   Current joint state
 * @param target  Desired end-effector position (world frame)
 */
export function solveIK(qInit: number[], target: THREE.Vector3): IKResult {
  let q = [...qInit];
  let converged = false;
  let iter = 0;
  let velocities: number[] = new Array(NUM_JOINTS).fill(0);

  for (iter = 0; iter < MAX_ITER; iter++) {
    const ee = getEndEffectorPosition(q);
    const dp = new THREE.Vector3().subVectors(target, ee);
    const error = dp.length();

    if (error < POS_THRESHOLD) {
      converged = true;
      break;
    }

    const J = computeJacobian(q);
    const dq = dampedLeastSquares(J, dp);
    velocities = dq;

    for (let j = 0; j < NUM_JOINTS; j++) {
      q[j] = clampJoint(q[j] + dq[j], j);
    }
  }

  const finalEE = getEndEffectorPosition(q);
  const error = finalEE.distanceTo(target);

  // Singularity detection: large joint velocities for small EE movement
  const velMagnitude = Math.sqrt(velocities.reduce((s, v) => s + v * v, 0));
  const nearSingularity = velMagnitude > 1.5 && error > 0.01;

  return { q, converged, iterations: iter, error, velocities, nearSingularity };
}

/**
 * Self-collision check.
 * Returns true if the proposed joint config is unsafe.
 */
export function checkSelfCollision(q: number[]): { safe: boolean; reason?: string } {
  const frames = forwardKinematics(q);

  // Floor check: no joint frame below Z = 0
  for (let i = 1; i <= NUM_JOINTS; i++) {
    const z = frames[i].elements[14];
    if (z < -0.01) {
      return { safe: false, reason: `Joint ${i} below floor (z=${z.toFixed(3)})` };
    }
  }

  // Base collision: wrist/EE must not be within 0.06 m of the base origin
  const eePos = new THREE.Vector3(
    frames[NUM_JOINTS].elements[12],
    frames[NUM_JOINTS].elements[13],
    frames[NUM_JOINTS].elements[14],
  );
  const baseRadius = 0.06;
  const xyDist = Math.sqrt(eePos.x * eePos.x + eePos.y * eePos.y);
  if (xyDist < baseRadius && eePos.z < 0.12) {
    return { safe: false, reason: 'End-effector too close to base' };
  }

  // Elbow self-hit: link 3 must not be too close to link 1 segment
  const p1 = new THREE.Vector3(frames[1].elements[12], frames[1].elements[13], frames[1].elements[14]);
  const p3 = new THREE.Vector3(frames[3].elements[12], frames[3].elements[13], frames[3].elements[14]);
  if (p1.distanceTo(p3) < 0.04) {
    return { safe: false, reason: 'Elbow collision with shoulder link' };
  }

  return { safe: true };
}
