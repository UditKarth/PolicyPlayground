/**
 * PolicyManager.ts
 * Manages ONNX Runtime Web inference for the SO-101 neural policy.
 * Input: [joint_positions (6), target_vector (3)] = 9 floats
 * Output: [joint_deltas (6)] = 6 floats
 */

import type { InferenceSession, Tensor } from 'onnxruntime-web';

export type PolicyMode = 'ik' | 'neural';

export interface PolicyOutput {
  jointDeltas: number[];
  latentVector: number[];   // 2D PCA projection for scatter plot
  confidence: number;
}

export class PolicyManager {
  private session: InferenceSession | null = null;
  private ort: typeof import('onnxruntime-web') | null = null;
  private modelLoaded = false;
  private loadError: string | null = null;

  // Mock latent history for PCA scatter (ring buffer, 200 points)
  private latentHistory: Array<{ x: number; y: number; t: number }> = [];
  private readonly HISTORY_MAX = 200;

  async loadModel(modelPath: string): Promise<void> {
    try {
      this.ort = await import('onnxruntime-web');
      // WASM backend — required for browser
      this.ort.env.wasm.wasmPaths = '/onnx/';
      this.session = await this.ort.InferenceSession.create(modelPath, {
        executionProviders: ['wasm'],
      });
      this.modelLoaded = true;
      this.loadError = null;
      console.log('[PolicyManager] Model loaded:', modelPath);
      console.log('[PolicyManager] Input names:', this.session.inputNames);
      console.log('[PolicyManager] Output names:', this.session.outputNames);
    } catch (err) {
      this.loadError = String(err);
      this.modelLoaded = false;
      console.warn('[PolicyManager] Could not load model, using mock policy.', err);
    }
  }

  get isLoaded(): boolean {
    return this.modelLoaded;
  }

  get error(): string | null {
    return this.loadError;
  }

  /**
   * Run inference (real ONNX or mock fallback).
   * @param jointPositions  Current 6-DOF joint angles (radians)
   * @param targetVector    3D vector from EE to target (meters)
   */
  async infer(jointPositions: number[], targetVector: number[]): Promise<PolicyOutput> {
    if (this.modelLoaded && this.session && this.ort) {
      return this._realInfer(jointPositions, targetVector);
    }
    return this._mockInfer(jointPositions, targetVector);
  }

  private async _realInfer(
    jointPositions: number[],
    targetVector: number[],
  ): Promise<PolicyOutput> {
    const inputData = new Float32Array([...jointPositions, ...targetVector]);
    const tensor = new this.ort!.Tensor('float32', inputData, [1, 9]) as Tensor;

    const inputName = this.session!.inputNames[0];
    const feeds: Record<string, Tensor> = { [inputName]: tensor };
    const results = await this.session!.run(feeds);

    const outputName = this.session!.outputNames[0];
    const outputData = results[outputName].data as Float32Array;
    const jointDeltas = Array.from(outputData.slice(0, 6));

    // If model outputs a latent vector, grab it; else mock
    let latentVector: number[] = [0, 0];
    if (this.session!.outputNames.length > 1) {
      const latentData = results[this.session!.outputNames[1]].data as Float32Array;
      latentVector = [latentData[0], latentData[1]];
    } else {
      latentVector = this._projectToLatent(jointPositions, targetVector);
    }

    this._pushLatent(latentVector[0], latentVector[1]);

    const confidence = Math.exp(-Math.sqrt(jointDeltas.reduce((s, d) => s + d * d, 0)));
    return { jointDeltas, latentVector, confidence };
  }

  private _mockInfer(jointPositions: number[], targetVector: number[]): PolicyOutput {
    // Simple proportional controller as mock — moves joints toward target
    const scale = 0.08;
    const jointDeltas = [
      -targetVector[1] * scale * 0.8,
      -targetVector[2] * scale,
       targetVector[2] * scale * 0.6,
       targetVector[0] * scale * 0.4,
       targetVector[1] * scale * 0.3,
       0,
    ];

    const latentVector = this._projectToLatent(jointPositions, targetVector);
    this._pushLatent(latentVector[0], latentVector[1]);

    const confidence = Math.max(
      0.1,
      1 - Math.sqrt(targetVector.reduce((s, v) => s + v * v, 0)) * 2,
    );
    return { jointDeltas, latentVector, confidence };
  }

  /**
   * Rough 2D PCA projection of [joints, target] → 2D latent coords.
   * Uses fixed principal components approximated from typical SO-101 trajectories.
   */
  private _projectToLatent(joints: number[], target: number[]): [number, number] {
    const state = [...joints, ...target];
    // PC1: weighted sum emphasizing elbow + shoulder
    const pc1 = state[1] * 0.45 + state[2] * 0.38 + state[3] * 0.21
              + target[0] * 0.52 + target[2] * 0.33;
    // PC2: base rotation + wrist
    const pc2 = state[0] * 0.60 + state[4] * 0.35 + target[1] * 0.48;
    return [pc1, pc2];
  }

  private _pushLatent(x: number, y: number) {
    this.latentHistory.push({ x, y, t: Date.now() });
    if (this.latentHistory.length > this.HISTORY_MAX) {
      this.latentHistory.shift();
    }
  }

  getLatentHistory(): Array<{ x: number; y: number; t: number }> {
    return this.latentHistory;
  }

  reset() {
    this.latentHistory = [];
  }
}

// Singleton
export const policyManager = new PolicyManager();
