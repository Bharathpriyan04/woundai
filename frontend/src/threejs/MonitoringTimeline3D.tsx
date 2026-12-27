import React, { useRef } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { Float, Html } from '@react-three/drei';
import * as THREE from 'three';

function TimelineNodes() {
  const group = useRef<THREE.Group>(null);
  useFrame((state) => {
    if (group.current) {
      group.current.rotation.y = Math.sin(state.clock.getElapsedTime() * 0.35) * 0.14;
    }
  });

  const nodes = [
    { x: -3.2, label: 'Day 1\nCapture', color: '#38bdf8', scale: 0.42 },
    { x: -1.1, label: 'Day 5\nSegment', color: '#22d3ee', scale: 0.36 },
    { x: 1.0, label: 'Day 9\nCompare', color: '#818cf8', scale: 0.31 },
    { x: 3.1, label: 'Day 14\nReview', color: '#34d399', scale: 0.27 },
  ];

  return (
    <group ref={group}>
      <mesh rotation={[0, 0, Math.PI / 2]}>
        <cylinderGeometry args={[0.02, 0.02, 7.2, 16]} />
        <meshStandardMaterial color="#38bdf8" emissive="#0284c7" emissiveIntensity={0.8} />
      </mesh>
      {nodes.map((n, i) => (
        <Float key={n.label} speed={1.5 + i * 0.2} floatIntensity={0.2}>
          <group position={[n.x, 0, 0]}>
            <mesh>
              <sphereGeometry args={[n.scale, 28, 28]} />
              <meshPhysicalMaterial
                color={n.color}
                emissive={n.color}
                emissiveIntensity={0.55}
                roughness={0.2}
                metalness={0.4}
                transparent
                opacity={0.85}
              />
            </mesh>
            <mesh rotation={[Math.PI / 2, 0, 0]}>
              <ringGeometry args={[n.scale + 0.14, n.scale + 0.18, 36]} />
              <meshBasicMaterial color={n.color} side={THREE.DoubleSide} transparent opacity={0.65} />
            </mesh>
            <Html position={[0, -0.95, 0]} center distanceFactor={8}>
              <div className="pointer-events-none whitespace-pre text-center text-[11px] font-medium text-slate-200">
                {n.label}
              </div>
            </Html>
          </group>
        </Float>
      ))}
    </group>
  );
}

export const MonitoringTimeline3D: React.FC<{ reducedMotion?: boolean }> = ({ reducedMotion }) => {
  if (reducedMotion) {
    return (
      <div className="flex flex-wrap items-center justify-around gap-4 py-6">
        {['Day 1 · Capture', 'Day 5 · Segment', 'Day 9 · Compare', 'Day 14 · Review'].map((step) => (
          <div key={step} className="glass-panel px-4 py-2 text-xs font-medium text-sky-200">
            {step}
          </div>
        ))}
      </div>
    );
  }
  return (
    <div className="h-44 w-full">
      <Canvas camera={{ position: [0, 0.3, 6.2], fov: 40 }} dpr={[1, 1.5]}>
        <ambientLight intensity={0.6} />
        <pointLight position={[0, 4, 4]} intensity={1.3} color="#38bdf8" />
        <TimelineNodes />
      </Canvas>
    </div>
  );
};
