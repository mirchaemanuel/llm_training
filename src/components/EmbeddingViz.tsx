import { useMemo, useRef } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { OrbitControls, Text, Grid } from '@react-three/drei';
import { EffectComposer, Bloom } from '@react-three/postprocessing';
import * as THREE from 'three';
import { pca3D } from '../utils/pca';
import { COLORS, tokenColorHex } from '../utils/colors';

interface Props {
  tokenEmb: Float32Array | null;
  tokenizer: { tokenToId: Record<string, number>; idToToken: string[] } | null;
  dModel: number;
}

function EmbeddingPoints({
  positions,
  colors,
  labels,
}: {
  positions: number[][];
  colors: number[];
  labels: string[];
}) {
  const pointsRef = useRef<THREE.Points>(null);
  const targetPositions = useRef<number[][]>(positions);
  const currentPositions = useRef<Float32Array>(
    new Float32Array(positions.length * 3)
  );

  // Initialize current positions
  useMemo(() => {
    for (let i = 0; i < positions.length; i++) {
      currentPositions.current[i * 3] = positions[i][0];
      currentPositions.current[i * 3 + 1] = positions[i][1];
      currentPositions.current[i * 3 + 2] = positions[i][2];
    }
  }, []);

  // Update target when positions change
  useMemo(() => {
    targetPositions.current = positions;
  }, [positions]);

  // Smooth lerp animation
  useFrame(() => {
    const points = pointsRef.current;
    if (!points) return;

    const geo = points.geometry;
    const posAttr = geo.getAttribute('position');
    if (!posAttr) return;

    const arr = posAttr.array as Float32Array;
    let needsUpdate = false;

    for (let i = 0; i < targetPositions.current.length; i++) {
      const target = targetPositions.current[i];
      for (let d = 0; d < 3; d++) {
        const idx = i * 3 + d;
        const diff = target[d] - arr[idx];
        if (Math.abs(diff) > 0.001) {
          arr[idx] += diff * 0.08;
          needsUpdate = true;
        }
      }
    }

    if (needsUpdate) {
      posAttr.needsUpdate = true;
    }
  });

  const geometry = useMemo(() => {
    const geo = new THREE.BufferGeometry();
    const posArr = new Float32Array(positions.length * 3);
    const colArr = new Float32Array(positions.length * 3);

    for (let i = 0; i < positions.length; i++) {
      posArr[i * 3] = positions[i][0];
      posArr[i * 3 + 1] = positions[i][1];
      posArr[i * 3 + 2] = positions[i][2];

      const c = new THREE.Color(colors[i]);
      colArr[i * 3] = c.r;
      colArr[i * 3 + 1] = c.g;
      colArr[i * 3 + 2] = c.b;
    }

    geo.setAttribute('position', new THREE.BufferAttribute(posArr, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(colArr, 3));
    return geo;
  }, [positions, colors]);

  return (
    <>
      <points ref={pointsRef} geometry={geometry}>
        <pointsMaterial
          vertexColors
          size={0.15}
          sizeAttenuation
          transparent
          opacity={0.9}
        />
      </points>
      {/* Labels */}
      {labels.map((label, i) => (
        <Text
          key={i}
          position={[positions[i][0], positions[i][1] + 0.12, positions[i][2]]}
          fontSize={0.06}
          color={`#${colors[i].toString(16).padStart(6, '0')}`}
          anchorX="center"
          anchorY="bottom"
          maxWidth={1}
        >
          {label === '\n' ? '\u21B5' : label}
        </Text>
      ))}
    </>
  );
}

export function EmbeddingViz({ tokenEmb, tokenizer, dModel }: Props) {
  const { positions, colors, labels } = useMemo(() => {
    if (!tokenEmb || !tokenizer) {
      return { positions: [] as number[][], colors: [] as number[], labels: [] as string[] };
    }

    const n = tokenizer.idToToken.length;
    const projected = pca3D(tokenEmb, n, dModel);

    // Scale to reasonable range
    let maxAbs = 0;
    for (const p of projected) {
      for (const v of p) {
        if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v);
      }
    }
    const scale = maxAbs > 0 ? 2 / maxAbs : 1;

    const positions = projected.map(p => p.map(v => v * scale));
    const colors = tokenizer.idToToken.map(w => tokenColorHex(w));
    const labels = tokenizer.idToToken;

    return { positions, colors, labels };
  }, [tokenEmb, tokenizer, dModel]);

  if (!tokenEmb || !tokenizer) {
    return (
      <div className="h-full flex items-center justify-center" style={{ color: COLORS.textDim }}>
        Initialize the model to see embedding space
      </div>
    );
  }

  return (
    <Canvas
      camera={{ position: [3, 2, 3], fov: 50 }}
      style={{ background: COLORS.bg }}
      gl={{ antialias: true }}
    >
      <ambientLight intensity={0.5} />
      <pointLight position={[10, 10, 10]} intensity={0.8} />

      <Grid
        args={[10, 10]}
        cellColor={COLORS.border}
        sectionColor={COLORS.borderLight}
        fadeDistance={15}
        infiniteGrid
        position={[0, -2, 0]}
      />

      <EmbeddingPoints
        positions={positions}
        colors={colors}
        labels={labels}
      />

      <OrbitControls
        enableDamping
        dampingFactor={0.05}
        autoRotate
        autoRotateSpeed={0.5}
      />

      <EffectComposer>
        <Bloom
          luminanceThreshold={0.6}
          luminanceSmoothing={0.9}
          intensity={0.4}
        />
      </EffectComposer>
    </Canvas>
  );
}
