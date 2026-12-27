import React, { useMemo, useRef, useState, useEffect } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { Float, Html, Sparkles, Torus, RoundedBox } from '@react-three/drei';
import * as THREE from 'three';

function TissueLayerModel({ reducedMotion }: { reducedMotion: boolean }) {
  const group = useRef<THREE.Group>(null);
  const scanRing = useRef<THREE.Mesh>(null);
  const outerRing = useRef<THREE.Mesh>(null);

  useFrame((state, delta) => {
    if (reducedMotion || !group.current) return;
    const t = state.clock.getElapsedTime();
    // Smooth mouse-responsive parallax + gentle cinematic float
    const targetRotY = state.pointer.x * 0.35 + Math.sin(t * 0.25) * 0.16;
    const targetRotX = -state.pointer.y * 0.18 + 0.38;
    group.current.rotation.y = THREE.MathUtils.lerp(group.current.rotation.y, targetRotY, delta * 2.4);
    group.current.rotation.x = THREE.MathUtils.lerp(group.current.rotation.x, targetRotX, delta * 2.4);

    if (scanRing.current) {
      scanRing.current.position.y = Math.sin(t * 1.15) * 1.25;
      scanRing.current.rotation.z = t * 0.5;
    }
    if (outerRing.current) {
      outerRing.current.rotation.z = -t * 0.25;
      outerRing.current.rotation.x = Math.PI / 2 + Math.sin(t * 0.4) * 0.1;
    }
  });

  // Abstract non-graphic educational tissue strata
  const layers = useMemo(
    () => [
      { y: 0.72, color: '#38bdf8', emissive: '#0284c7', opacity: 0.42, label: 'Epidermis AI Mesh', w: 3.3, d: 2.35 },
      { y: 0.08, color: '#818cf8', emissive: '#4f46e5', opacity: 0.38, label: 'Dermis Contour Layer', w: 3.55, d: 2.55 },
      { y: -0.58, color: '#22d3ee', emissive: '#0891b2', opacity: 0.28, label: 'Subcutaneous Depth Map', w: 3.8, d: 2.75 },
    ],
    []
  );

  return (
    <group ref={group} position={[0, -0.1, 0]}>
      {/* Holographic non-graphic tissue strata */}
      {layers.map((layer, idx) => (
        <group key={layer.label} position={[0, layer.y, 0]}>
          <RoundedBox args={[layer.w, 0.14, layer.d]} radius={0.07} smoothness={4}>
            <meshPhysicalMaterial
              color={layer.color}
              emissive={layer.emissive}
              emissiveIntensity={0.45}
              transparent
              opacity={layer.opacity}
              roughness={0.2}
              metalness={0.35}
              clearcoat={1}
              clearcoatRoughness={0.15}
            />
          </RoundedBox>
          <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, 0.075, 0]}>
            <planeGeometry args={[layer.w - 0.18, layer.d - 0.18, 14, 10]} />
            <meshBasicMaterial color={idx === 1 ? '#a78bfa' : '#38bdf8'} wireframe transparent opacity={0.18} />
          </mesh>
        </group>
      ))}

      {/* Central abstract segmented ROI prism (non-graphic cyan core) */}
      <Float speed={reducedMotion ? 0 : 2.2} rotationIntensity={0.08} floatIntensity={0.25}>
        <mesh position={[0, 0.85, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[0.42, 0.68, 48]} />
          <meshStandardMaterial color="#22d3ee" emissive="#22d3ee" emissiveIntensity={1.6} side={THREE.DoubleSide} />
        </mesh>
        <mesh position={[0, 0.83, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <circleGeometry args={[0.41, 40]} />
          <meshStandardMaterial color="#38bdf8" emissive="#0ea5e9" emissiveIntensity={0.65} transparent opacity={0.55} />
        </mesh>
      </Float>

      {/* Animated laser-style AI scanning ring */}
      <mesh ref={scanRing} rotation={[Math.PI / 2, 0, 0]}>
        <torusGeometry args={[2.35, 0.024, 16, 80]} />
        <meshStandardMaterial color="#38bdf8" emissive="#38bdf8" emissiveIntensity={2.1} />
      </mesh>

      {/* Outer orbital calibration ring */}
      <Torus ref={outerRing} args={[2.85, 0.015, 12, 100]} rotation={[Math.PI / 2, 0, 0]}>
        <meshStandardMaterial color="#a78bfa" emissive="#8b5cf6" emissiveIntensity={1.2} transparent opacity={0.7} />
      </Torus>

      {/* Floating holographic data labels */}
      <Html position={[2.2, 1.05, 0.6]} center distanceFactor={9} zIndexRange={[10, 0]}>
        <div className="pointer-events-none whitespace-nowrap rounded-xl border border-sky-400/40 bg-slate-950/75 px-3 py-1.5 text-[11px] font-medium text-sky-200 shadow-glow backdrop-blur-md">
          <span className="mr-1.5 inline-block h-1.5 w-1.5 rounded-full bg-cyan-300" />
          U-Net Segmentation
        </div>
      </Html>
      <Html position={[-2.35, 0.15, 0.4]} center distanceFactor={9} zIndexRange={[10, 0]}>
        <div className="pointer-events-none whitespace-nowrap rounded-xl border border-violet-400/40 bg-slate-950/75 px-3 py-1.5 text-[11px] font-medium text-violet-200 shadow-glowPurple backdrop-blur-md">
          <span className="mr-1.5 inline-block h-1.5 w-1.5 rounded-full bg-violet-300" />
          Grad-CAM Explainability
        </div>
      </Html>
      <Html position={[2.0, -0.78, -0.3]} center distanceFactor={9} zIndexRange={[10, 0]}>
        <div className="pointer-events-none whitespace-nowrap rounded-xl border border-emerald-400/40 bg-slate-950/75 px-3 py-1.5 text-[11px] font-medium text-emerald-200 backdrop-blur-md">
          <span className="mr-1.5 inline-block h-1.5 w-1.5 rounded-full bg-emerald-300" />
          OOD Uncertainty Gate
        </div>
      </Html>
    </group>
  );
}

function WebGLFallback() {
  return (
    <div className="relative flex h-full w-full items-center justify-center overflow-hidden rounded-3xl border border-sky-400/20 bg-gradient-to-br from-slate-950 via-[#0c1a3a] to-indigo-950/60">
      <div className="h-56 w-56 rounded-full bg-sky-500/20 blur-3xl" />
      <div className="absolute flex flex-col items-center gap-3 text-center">
        <div className="h-28 w-44 rounded-2xl border border-sky-400/40 bg-sky-400/10 shadow-glow backdrop-blur-md" />
        <div className="-mt-16 h-28 w-48 rounded-2xl border border-violet-400/30 bg-violet-400/10 backdrop-blur-md" />
        <span className="mt-4 text-xs font-medium tracking-wider text-sky-300 uppercase">
          3D Educational Tissue Model (Fallback View)
        </span>
      </div>
    </div>
  );
}

export const TissueHeroScene: React.FC<{ reducedMotion?: boolean }> = ({ reducedMotion = false }) => {
  const [webglOk, setWebglOk] = useState(true);

  useEffect(() => {
    try {
      const canvas = document.createElement('canvas');
      const gl = canvas.getContext('webgl') || canvas.getContext('experimental-webgl');
      if (!gl) setWebglOk(false);
    } catch {
      setWebglOk(false);
    }
  }, []);

  if (!webglOk) return <WebGLFallback />;

  return (
    <div className="h-full w-full">
      <Canvas camera={{ position: [0, 1.35, 7.2], fov: 42 }} dpr={[1, 2]}>
        <color attach="background" args={['#050814']} />
        <fog attach="fog" args={['#050814', 8, 19]} />
        <ambientLight intensity={0.45} />
        <directionalLight position={[5, 8, 5]} intensity={1.4} color="#e0f2fe" />
        <pointLight position={[-5, 2, 3]} intensity={1.3} color="#a78bfa" />
        <pointLight position={[4, -2, 2]} intensity={1.1} color="#22d3ee" />
        <TissueLayerModel reducedMotion={reducedMotion} />
        {!reducedMotion && (
          <Sparkles count={75} scale={9} size={1.8} speed={0.35} color="#38bdf8" opacity={0.55} />
        )}
      </Canvas>
    </div>
  );
};
