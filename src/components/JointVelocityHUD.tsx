/**
 * JointVelocityHUD.tsx
 * Real-time bar graph of per-joint velocities with singularity highlighting.
 */

import React, { useMemo } from 'react';

interface Props {
  velocities: number[];
  nearSingularity: boolean;
}

const JOINT_NAMES = ['J1 Base', 'J2 Shldr', 'J3 Elbow', 'J4 Wrist P', 'J5 Wrist R', 'J6 Tool'];
const MAX_VEL = 0.8; // rad/step — considered max for display

export default function JointVelocityHUD({ velocities, nearSingularity }: Props) {
  const bars = useMemo(
    () =>
      velocities.map((v, i) => {
        const abs = Math.abs(v);
        const pct = Math.min(100, (abs / MAX_VEL) * 100);
        const isSingular = nearSingularity && pct > 60;
        return { label: JOINT_NAMES[i], pct, value: v, isSingular };
      }),
    [velocities, nearSingularity],
  );

  return (
    <div className="hud-card">
      <div className="hud-title">
        Joint Velocities
        {nearSingularity && <span className="singular-badge">NEAR SINGULARITY</span>}
      </div>
      <div className="velocity-bars">
        {bars.map(({ label, pct, value, isSingular }) => (
          <div key={label} className="vel-row">
            <span className="vel-label">{label}</span>
            <div className="vel-track">
              <div
                className={`vel-fill ${isSingular ? 'singular' : ''}`}
                style={{ width: `${pct}%` }}
              />
            </div>
            <span className={`vel-value ${isSingular ? 'singular-text' : ''}`}>
              {value.toFixed(3)}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}
