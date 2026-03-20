/**
 * ControlPanel.tsx
 * Mode toggle (IK / Neural Policy), model upload, and reset controls.
 */

import React, { useRef } from 'react';
import type { PolicyMode } from '../lib/PolicyManager';

interface Props {
  mode: PolicyMode;
  onModeChange: (m: PolicyMode) => void;
  onModelUpload: (f: File) => Promise<void>;
  onReset: () => void;
  modelLoaded: boolean;
  modelLoading: boolean;
}

export default function ControlPanel({
  mode,
  onModeChange,
  onModelUpload,
  onReset,
  modelLoaded,
  modelLoading,
}: Props) {
  const fileRef = useRef<HTMLInputElement>(null);

  const handleFile = (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (f) onModelUpload(f);
  };

  return (
    <div className="hud-card control-panel">
      <div className="hud-title">Control Panel</div>

      {/* Mode toggle */}
      <div className="mode-toggle">
        <button
          className={`mode-btn ${mode === 'ik' ? 'active' : ''}`}
          onClick={() => onModeChange('ik')}
        >
          IK Mode
        </button>
        <button
          className={`mode-btn ${mode === 'neural' ? 'active' : ''}`}
          onClick={() => onModeChange('neural')}
          disabled={!modelLoaded && !modelLoading}
          title={!modelLoaded ? 'Upload a policy.onnx first' : ''}
        >
          Neural Policy
        </button>
      </div>

      {/* ONNX model loader */}
      <div className="model-loader">
        <input
          ref={fileRef}
          type="file"
          accept=".onnx"
          style={{ display: 'none' }}
          onChange={handleFile}
        />
        <button
          className="upload-btn"
          onClick={() => fileRef.current?.click()}
          disabled={modelLoading}
        >
          {modelLoading ? 'Loading…' : modelLoaded ? 'Reload Model' : 'Upload policy.onnx'}
        </button>
        <span className={`model-status ${modelLoaded ? 'loaded' : 'mock'}`}>
          {modelLoaded ? 'ONNX loaded' : 'Mock policy active'}
        </span>
      </div>

      {/* Info */}
      <div className="panel-info">
        <p>
          <strong>IK Mode:</strong> Jacobian DLS solver tracks the green target.
          Drag the target gizmo to move it.
        </p>
        <p>
          <strong>Neural Mode:</strong> ONNX policy outputs Δq at each frame.
          Upload a <code>policy.onnx</code> with input shape [1,9] and output [1,6].
        </p>
        <p>
          <strong>Safety:</strong> Self-collision detection blocks invalid moves.
        </p>
      </div>

      <button className="reset-btn" onClick={onReset}>
        Reset Robot
      </button>
    </div>
  );
}
