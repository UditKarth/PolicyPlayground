/**
 * RobotScene.tsx
 * Main React Three Fiber scene with the SO-101 robot, TransformControls target,
 * IK solving, neural policy inference, and safety filtering.
 * ROS convention: Z-up, X-forward.
 */

import React, {
  useRef,
  useState,
  useCallback,
  useEffect,
  useMemo,
} from 'react';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import {
  OrbitControls,
  TransformControls,
  Grid,
  Environment,
  Line,
} from '@react-three/drei';
import * as THREE from 'three';

import {
  forwardKinematics,
  getEndEffectorPosition,
  solveIK,
  checkSelfCollision,
  SO101_DH,
  NUM_JOINTS,
  type IKResult,
} from '../lib/IK_Solver';
import { policyManager, type PolicyMode } from '../lib/PolicyManager';
import JointVelocityHUD from './JointVelocityHUD';
import LatentSpaceMap from './LatentSpaceMap';
import ControlPanel from './ControlPanel';

// ─── Types ───────────────────────────────────────────────────────────────────

export interface RobotState {
  joints: number[];
  velocities: number[];
  nearSingularity: boolean;
  safetyIntervention: boolean;
  safetyReason: string;
  mode: PolicyMode;
  ikResult: IKResult | null;
  eePosition: THREE.Vector3;
  confidence: number;
  latentHistory: Array<{ x: number; y: number; t: number }>;
}

const INITIAL_JOINTS = [0, 0.2, -0.3, 0, 0, 0];

// ─── Link geometry helpers ────────────────────────────────────────────────────

interface LinkProps {
  start: THREE.Vector3;
  end: THREE.Vector3;
  radius?: number;
  color?: string;
}

function RobotLink({ start, end, radius = 0.018, color = '#4a9eff' }: LinkProps) {
  const dir = new THREE.Vector3().subVectors(end, start);
  const length = dir.length();
  if (length < 0.001) return null;

  const mid = new THREE.Vector3().addVectors(start, end).multiplyScalar(0.5);
  const quaternion = new THREE.Quaternion();
  quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.clone().normalize());

  return (
    <group position={mid} quaternion={quaternion}>
      <mesh castShadow>
        <cylinderGeometry args={[radius, radius, length, 12]} />
        <meshStandardMaterial color={color} roughness={0.3} metalness={0.6} />
      </mesh>
    </group>
  );
}

interface JointProps {
  position: THREE.Vector3;
  highlight?: boolean;
  radius?: number;
}

function JointSphere({ position, highlight = false, radius = 0.025 }: JointProps) {
  return (
    <mesh position={position} castShadow>
      <sphereGeometry args={[radius, 16, 16]} />
      <meshStandardMaterial
        color={highlight ? '#ff4444' : '#ff9900'}
        emissive={highlight ? '#ff0000' : '#000000'}
        emissiveIntensity={highlight ? 0.4 : 0}
        roughness={0.2}
        metalness={0.7}
      />
    </mesh>
  );
}

// ─── Robot arm mesh ───────────────────────────────────────────────────────────

interface RobotArmProps {
  joints: number[];
  nearSingularity: boolean;
}

function RobotArm({ joints, nearSingularity }: RobotArmProps) {
  const frames = useMemo(() => forwardKinematics(joints), [joints]);

  const positions = useMemo(
    () =>
      frames.map(
        (m) => new THREE.Vector3(m.elements[12], m.elements[13], m.elements[14]),
      ),
    [frames],
  );

  // Link colors
  const linkColors = ['#3a8fe8', '#4a9eff', '#5ab0ff', '#3a8fe8', '#2a7fd8', '#6ac0ff'];

  return (
    <group>
      {/* Base cylinder */}
      <mesh position={[0, 0, 0.044]} castShadow receiveShadow>
        <cylinderGeometry args={[0.055, 0.065, 0.088, 20]} />
        <meshStandardMaterial color="#222" roughness={0.4} metalness={0.8} />
      </mesh>

      {/* Links */}
      {positions.slice(0, NUM_JOINTS).map((pos, i) => (
        <React.Fragment key={i}>
          <RobotLink
            start={pos}
            end={positions[i + 1]}
            color={nearSingularity && i > 2 ? '#ff6644' : linkColors[i]}
            radius={0.018 - i * 0.001}
          />
          <JointSphere position={pos} highlight={nearSingularity && i > 2} />
        </React.Fragment>
      ))}

      {/* End-effector */}
      <JointSphere position={positions[NUM_JOINTS]} radius={0.02} />
    </group>
  );
}

// ─── Target marker ────────────────────────────────────────────────────────────

interface TargetMarkerProps {
  targetRef: React.MutableRefObject<THREE.Mesh>;
}

function TargetMarker({ targetRef }: TargetMarkerProps) {
  return (
    <mesh ref={targetRef as any} position={[0.2, 0.1, 0.35]}>
      <octahedronGeometry args={[0.022, 0]} />
      <meshStandardMaterial
        color="#00ffaa"
        emissive="#00ffaa"
        emissiveIntensity={0.5}
        transparent
        opacity={0.85}
      />
    </mesh>
  );
}

// ─── IK + dashed line inner component ────────────────────────────────────────

interface IKControllerProps {
  joints: number[];
  setRobotState: React.Dispatch<React.SetStateAction<RobotState>>;
  targetRef: React.MutableRefObject<THREE.Mesh>;
  mode: PolicyMode;
}

function IKController({ joints, setRobotState, targetRef, mode }: IKControllerProps) {
  const frameCount = useRef(0);

  useFrame(async () => {
    frameCount.current++;
    // Run every 2 frames to reduce CPU load
    if (frameCount.current % 2 !== 0) return;

    const target = targetRef.current
      ? new THREE.Vector3().setFromMatrixPosition(targetRef.current.matrixWorld)
      : new THREE.Vector3(0.2, 0.1, 0.35);

    if (mode === 'ik') {
      const result = solveIK(joints, target);
      const safetyCheck = checkSelfCollision(result.q);

      setRobotState((prev) => ({
        ...prev,
        joints: safetyCheck.safe ? result.q : prev.joints,
        velocities: result.velocities,
        nearSingularity: result.nearSingularity,
        safetyIntervention: !safetyCheck.safe,
        safetyReason: safetyCheck.reason ?? '',
        ikResult: result,
        eePosition: getEndEffectorPosition(result.q),
      }));
    } else {
      // Neural policy mode
      const ee = getEndEffectorPosition(joints);
      const targetVec = [target.x - ee.x, target.y - ee.y, target.z - ee.z];
      const output = await policyManager.infer(joints, targetVec);

      const newJoints = joints.map((q, i) => q + output.jointDeltas[i] * 0.5);
      const safetyCheck = checkSelfCollision(newJoints);

      setRobotState((prev) => ({
        ...prev,
        joints: safetyCheck.safe ? newJoints : prev.joints,
        velocities: output.jointDeltas,
        nearSingularity: false,
        safetyIntervention: !safetyCheck.safe,
        safetyReason: safetyCheck.reason ?? '',
        ikResult: null,
        eePosition: getEndEffectorPosition(newJoints),
        confidence: output.confidence,
        latentHistory: policyManager.getLatentHistory(),
      }));
    }
  });

  return null;
}

// ─── Dashed goal line ─────────────────────────────────────────────────────────

interface GoalLineProps {
  eePos: THREE.Vector3;
  targetRef: React.MutableRefObject<THREE.Mesh>;
}

function GoalLine({ eePos, targetRef }: GoalLineProps) {
  const [targetPos, setTargetPos] = useState<THREE.Vector3>(new THREE.Vector3(0.2, 0.1, 0.35));

  useFrame(() => {
    if (targetRef.current) {
      const p = new THREE.Vector3().setFromMatrixPosition(targetRef.current.matrixWorld);
      setTargetPos(p.clone());
    }
  });

  const dist = eePos.distanceTo(targetPos);
  if (dist < 0.005) return null;

  return (
    <Line
      points={[eePos, targetPos]}
      color="#00ffaa"
      lineWidth={1}
      dashed
      dashSize={0.02}
      gapSize={0.015}
      opacity={0.6}
      transparent
    />
  );
}

// ─── Main Scene inner ─────────────────────────────────────────────────────────

interface SceneInnerProps {
  robotState: RobotState;
  setRobotState: React.Dispatch<React.SetStateAction<RobotState>>;
  targetRef: React.MutableRefObject<THREE.Mesh>;
  orbitRef: React.MutableRefObject<any>;
}

function SceneInner({ robotState, setRobotState, targetRef, orbitRef }: SceneInnerProps) {
  const { camera, gl } = useThree();

  return (
    <>
      <ambientLight intensity={0.4} />
      <directionalLight
        position={[2, 3, 2]}
        intensity={1.2}
        castShadow
        shadow-mapSize={[2048, 2048]}
      />
      <pointLight position={[-1, 2, -1]} intensity={0.5} color="#6699ff" />

      {/* Ground grid */}
      <Grid
        args={[4, 4]}
        cellSize={0.1}
        cellThickness={0.5}
        cellColor="#2a4a6a"
        sectionSize={0.5}
        sectionThickness={1}
        sectionColor="#3a6a9a"
        fadeDistance={6}
        position={[0, 0, 0]}
        rotation={[Math.PI / 2, 0, 0]}
      />

      {/* Axis indicators (ROS: Z-up, X-forward) */}
      <arrowHelper args={[new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 0, 0), 0.15, '#ff4444', 0.03, 0.02]} />
      <arrowHelper args={[new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 0), 0.15, '#44ff44', 0.03, 0.02]} />
      <arrowHelper args={[new THREE.Vector3(0, 0, 1), new THREE.Vector3(0, 0, 0), 0.15, '#4444ff', 0.03, 0.02]} />

      {/* Robot */}
      <RobotArm joints={robotState.joints} nearSingularity={robotState.nearSingularity} />

      {/* Goal dashed line */}
      <GoalLine eePos={robotState.eePosition} targetRef={targetRef} />

      {/* Target with TransformControls */}
      <TargetMarker targetRef={targetRef} />
      <TransformControls
        object={targetRef.current || undefined}
        mode="translate"
        size={0.6}
        onMouseDown={() => { if (orbitRef.current) orbitRef.current.enabled = false; }}
        onMouseUp={() => { if (orbitRef.current) orbitRef.current.enabled = true; }}
      />

      {/* IK solver (runs in useFrame) */}
      <IKController
        joints={robotState.joints}
        setRobotState={setRobotState}
        targetRef={targetRef}
        mode={robotState.mode}
      />

      <OrbitControls ref={orbitRef} makeDefault />
      <Environment preset="city" />
    </>
  );
}

// ─── Root component ───────────────────────────────────────────────────────────

export default function RobotScene() {
  const targetRef = useRef<THREE.Mesh>(null!);
  const orbitRef = useRef<any>(null);
  const [modelPath, setModelPath] = useState<string | null>(null);
  const [modelLoading, setModelLoading] = useState(false);

  const [robotState, setRobotState] = useState<RobotState>({
    joints: [...INITIAL_JOINTS],
    velocities: new Array(NUM_JOINTS).fill(0),
    nearSingularity: false,
    safetyIntervention: false,
    safetyReason: '',
    mode: 'ik',
    ikResult: null,
    eePosition: getEndEffectorPosition(INITIAL_JOINTS),
    confidence: 1,
    latentHistory: [],
  });

  const handleModeChange = useCallback((mode: PolicyMode) => {
    setRobotState((prev) => ({ ...prev, mode }));
  }, []);

  const handleModelUpload = useCallback(async (file: File) => {
    setModelLoading(true);
    const url = URL.createObjectURL(file);
    await policyManager.loadModel(url);
    setModelPath(url);
    setModelLoading(false);
  }, []);

  const handleReset = useCallback(() => {
    setRobotState((prev) => ({
      ...prev,
      joints: [...INITIAL_JOINTS],
      velocities: new Array(NUM_JOINTS).fill(0),
      nearSingularity: false,
      safetyIntervention: false,
      safetyReason: '',
    }));
    policyManager.reset();
  }, []);

  return (
    <div className="playground-root">
      {/* 3D Viewport */}
      <div className="viewport">
        <Canvas
          shadows
          camera={{ position: [0.6, 0.4, 0.8], fov: 50, near: 0.001, far: 50 }}
          gl={{ antialias: true }}
          style={{ background: '#0a0f1a' }}
        >
          <SceneInner
            robotState={robotState}
            setRobotState={setRobotState}
            targetRef={targetRef}
            orbitRef={orbitRef}
          />
        </Canvas>

        {/* Safety overlay */}
        {robotState.safetyIntervention && (
          <div className="safety-banner">
            <span className="safety-icon">⚠</span>
            <span>SAFETY INTERVENTION — {robotState.safetyReason}</span>
          </div>
        )}

        {/* Mode badge */}
        <div className={`mode-badge ${robotState.mode}`}>
          {robotState.mode === 'ik' ? 'IK MODE' : 'NEURAL POLICY'}
        </div>

        {/* EE position readout */}
        <div className="ee-readout">
          EE: x={robotState.eePosition.x.toFixed(3)} y={robotState.eePosition.y.toFixed(3)} z={robotState.eePosition.z.toFixed(3)}
          {robotState.mode === 'neural' && (
            <span className="confidence"> conf={robotState.confidence.toFixed(2)}</span>
          )}
        </div>
      </div>

      {/* Right panel: HUDs */}
      <div className="hud-panel">
        <ControlPanel
          mode={robotState.mode}
          onModeChange={handleModeChange}
          onModelUpload={handleModelUpload}
          onReset={handleReset}
          modelLoaded={policyManager.isLoaded}
          modelLoading={modelLoading}
        />
        <JointVelocityHUD
          velocities={robotState.velocities}
          nearSingularity={robotState.nearSingularity}
        />
        <LatentSpaceMap
          history={robotState.latentHistory}
          mode={robotState.mode}
        />
      </div>
    </div>
  );
}
