/**
 * LatentSpaceMap.tsx
 * 2D scatter plot of the neural policy's latent space (PCA projection).
 * Uses SVG for rendering — no extra chart lib required.
 */

import React, { useMemo } from 'react';
import type { PolicyMode } from '../lib/PolicyManager';

interface Props {
  history: Array<{ x: number; y: number; t: number }>;
  mode: PolicyMode;
}

const SVG_W = 260;
const SVG_H = 180;
const PAD = 20;

export default function LatentSpaceMap({ history, mode }: Props) {
  // Normalize points into SVG space
  const { points, xRange, yRange } = useMemo(() => {
    if (history.length === 0) {
      return { points: [], xRange: [-1, 1] as [number, number], yRange: [-1, 1] as [number, number] };
    }
    const xs = history.map((p) => p.x);
    const ys = history.map((p) => p.y);
    const xMin = Math.min(...xs);
    const xMax = Math.max(...xs);
    const yMin = Math.min(...ys);
    const yMax = Math.max(...ys);
    const xPad = Math.max((xMax - xMin) * 0.1, 0.1);
    const yPad = Math.max((yMax - yMin) * 0.1, 0.1);

    const scaleX = (x: number) =>
      PAD + ((x - (xMin - xPad)) / (xMax - xMin + 2 * xPad)) * (SVG_W - 2 * PAD);
    const scaleY = (y: number) =>
      SVG_H - PAD - ((y - (yMin - yPad)) / (yMax - yMin + 2 * yPad)) * (SVG_H - 2 * PAD);

    const now = Date.now();
    const points = history.map((p, i) => ({
      sx: scaleX(p.x),
      sy: scaleY(p.y),
      age: Math.min(1, (now - p.t) / 8000), // 0=new, 1=old
      isLatest: i === history.length - 1,
    }));

    return {
      points,
      xRange: [xMin, xMax] as [number, number],
      yRange: [yMin, yMax] as [number, number],
    };
  }, [history]);

  return (
    <div className="hud-card">
      <div className="hud-title">
        Latent Space
        {mode === 'ik' && <span className="latent-sub">PCA · IK trajectories</span>}
        {mode === 'neural' && <span className="latent-sub">PCA · Neural policy</span>}
      </div>

      <svg
        width={SVG_W}
        height={SVG_H}
        style={{ background: '#0d1520', borderRadius: 6, display: 'block' }}
      >
        {/* Grid lines */}
        {[0.25, 0.5, 0.75].map((t) => (
          <React.Fragment key={t}>
            <line
              x1={PAD + (SVG_W - 2 * PAD) * t}
              y1={PAD}
              x2={PAD + (SVG_W - 2 * PAD) * t}
              y2={SVG_H - PAD}
              stroke="#1e3050"
              strokeWidth={1}
            />
            <line
              x1={PAD}
              y1={PAD + (SVG_H - 2 * PAD) * t}
              x2={SVG_W - PAD}
              y2={PAD + (SVG_H - 2 * PAD) * t}
              stroke="#1e3050"
              strokeWidth={1}
            />
          </React.Fragment>
        ))}

        {/* Axes labels */}
        <text x={SVG_W / 2} y={SVG_H - 4} textAnchor="middle" fill="#3a6a9a" fontSize={9}>
          PC1
        </text>
        <text
          x={8}
          y={SVG_H / 2}
          textAnchor="middle"
          fill="#3a6a9a"
          fontSize={9}
          transform={`rotate(-90, 8, ${SVG_H / 2})`}
        >
          PC2
        </text>

        {/* Trajectory line */}
        {points.length > 1 && (
          <polyline
            points={points.map((p) => `${p.sx},${p.sy}`).join(' ')}
            fill="none"
            stroke="#1a4a7a"
            strokeWidth={1}
            opacity={0.5}
          />
        )}

        {/* Points */}
        {points.map((p, i) => (
          <circle
            key={i}
            cx={p.sx}
            cy={p.sy}
            r={p.isLatest ? 5 : 3}
            fill={
              p.isLatest
                ? mode === 'neural'
                  ? '#00ffaa'
                  : '#4a9eff'
                : `rgba(74, 158, 255, ${1 - p.age * 0.85})`
            }
            opacity={p.isLatest ? 1 : 0.6}
          />
        ))}

        {/* Empty state */}
        {points.length === 0 && (
          <text x={SVG_W / 2} y={SVG_H / 2} textAnchor="middle" fill="#3a5a7a" fontSize={11}>
            Move the target to populate
          </text>
        )}
      </svg>

      <div className="latent-stats">
        <span>{history.length} points</span>
        <span>
          x∈[{xRange[0].toFixed(2)}, {xRange[1].toFixed(2)}]
        </span>
      </div>
    </div>
  );
}
