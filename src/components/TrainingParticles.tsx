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
  step: number;
  loss: number;
  tokensPerSec: number;
}

const TRAIL_LENGTH = 5;

function TrainingPoints({
  positions,
  colors,
  labels,
}: {
  positions: number[][];
  colors: number[];
  labels: string[];
}) {
  const pointsRef = useRef<THREE.Points>(null);
  const trailRef = useRef<THREE.LineSegments>(null);
  const targetPositions = useRef<number[][]>(positions);
  const currentPositions = useRef<Float32Array>(new Float32Array(positions.length * 3));
  const trailHistory = useRef<Float32Array[]>([]);
  const velocities = useRef<Float32Array>(new Float32Array(positions.length));

  // Initialize current positions
  useMemo(() => {
    for (let i = 0; i < positions.length; i++) {
      currentPositions.current[i * 3] = positions[i][0];
      currentPositions.current[i * 3 + 1] = positions[i][1];
      currentPositions.current[i * 3 + 2] = positions[i][2];
    }
  }, []);

  // Update targets when positions change + track trail
  useMemo(() => {
    // Compute velocities (how much each point moved)
    const prevTarget = targetPositions.current;
    for (let i = 0; i < Math.min(positions.length, prevTarget.length); i++) {
      let dist = 0;
      for (let d = 0; d < 3; d++) {
        const diff = positions[i][d] - (prevTarget[i]?.[d] ?? 0);
        dist += diff * diff;
      }
      velocities.current[i] = Math.sqrt(dist);
    }

    targetPositions.current = positions;

    // Save snapshot to trail history
    const snapshot = new Float32Array(positions.length * 3);
    for (let i = 0; i < positions.length; i++) {
      snapshot[i * 3] = positions[i][0];
      snapshot[i * 3 + 1] = positions[i][1];
      snapshot[i * 3 + 2] = positions[i][2];
    }
    trailHistory.current.push(snapshot);
    if (trailHistory.current.length > TRAIL_LENGTH) {
      trailHistory.current.shift();
    }
  }, [positions]);

  // Smooth lerp animation
  useFrame(() => {
    const points = pointsRef.current;
    if (!points) return;

    const geo = points.geometry;
    const posAttr = geo.getAttribute('position');
    const sizeAttr = geo.getAttribute('size');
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

    // Update point sizes based on velocity
    if (sizeAttr) {
      const sArr = sizeAttr.array as Float32Array;
      for (let i = 0; i < velocities.current.length && i < sArr.length; i++) {
        const baseSize = 0.15;
        const velBonus = Math.min(velocities.current[i] * 2, 0.3);
        sArr[i] = baseSize + velBonus;
      }
      sizeAttr.needsUpdate = true;
    }

    // Update trail lines
    if (trailRef.current && trailHistory.current.length > 1) {
      const trailGeo = trailRef.current.geometry;
      const trailPos = trailGeo.getAttribute('position');
      if (trailPos) {
        const tArr = trailPos.array as Float32Array;
        let writeIdx = 0;
        const hist = trailHistory.current;
        const n = targetPositions.current.length;
        for (let i = 0; i < n; i++) {
          for (let t = 0; t < hist.length - 1; t++) {
            // Line from hist[t] to hist[t+1] for point i
            const idx = writeIdx * 3;
            tArr[idx] = hist[t][i * 3];
            tArr[idx + 1] = hist[t][i * 3 + 1];
            tArr[idx + 2] = hist[t][i * 3 + 2];
            writeIdx++;
            tArr[idx + 3] = hist[t + 1][i * 3];
            tArr[idx + 4] = hist[t + 1][i * 3 + 1];
            tArr[idx + 5] = hist[t + 1][i * 3 + 2];
            writeIdx++;
          }
        }
        trailPos.needsUpdate = true;
      }
    }
  });

  const geometry = useMemo(() => {
    const geo = new THREE.BufferGeometry();
    const posArr = new Float32Array(positions.length * 3);
    const colArr = new Float32Array(positions.length * 3);
    const sizeArr = new Float32Array(positions.length);

    for (let i = 0; i < positions.length; i++) {
      posArr[i * 3] = positions[i][0];
      posArr[i * 3 + 1] = positions[i][1];
      posArr[i * 3 + 2] = positions[i][2];

      const c = new THREE.Color(colors[i]);
      colArr[i * 3] = c.r;
      colArr[i * 3 + 1] = c.g;
      colArr[i * 3 + 2] = c.b;

      sizeArr[i] = 0.15;
    }

    geo.setAttribute('position', new THREE.BufferAttribute(posArr, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(colArr, 3));
    geo.setAttribute('size', new THREE.BufferAttribute(sizeArr, 1));
    return geo;
  }, [positions, colors]);

  // Trail geometry
  const trailGeometry = useMemo(() => {
    const n = positions.length;
    const maxSegments = n * (TRAIL_LENGTH - 1);
    const geo = new THREE.BufferGeometry();
    const posArr = new Float32Array(maxSegments * 2 * 3); // 2 vertices per segment
    const colArr = new Float32Array(maxSegments * 2 * 3);

    // Initialize trail colors (fading)
    for (let i = 0; i < n; i++) {
      const c = new THREE.Color(colors[i]);
      for (let t = 0; t < TRAIL_LENGTH - 1; t++) {
        const segIdx = i * (TRAIL_LENGTH - 1) + t;
        const opacity = (t + 1) / TRAIL_LENGTH;
        colArr[segIdx * 6] = c.r * opacity;
        colArr[segIdx * 6 + 1] = c.g * opacity;
        colArr[segIdx * 6 + 2] = c.b * opacity;
        colArr[segIdx * 6 + 3] = c.r * opacity;
        colArr[segIdx * 6 + 4] = c.g * opacity;
        colArr[segIdx * 6 + 5] = c.b * opacity;
      }
    }

    geo.setAttribute('position', new THREE.BufferAttribute(posArr, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(colArr, 3));
    return geo;
  }, [positions.length, colors]);

  return (
    <>
      <points ref={pointsRef} geometry={geometry}>
        <pointsMaterial
          vertexColors
          size={0.15}
          sizeAttenuation
          transparent
          opacity={0.95}
        />
      </points>

      <lineSegments ref={trailRef} geometry={trailGeometry}>
        <lineBasicMaterial vertexColors transparent opacity={0.3} />
      </lineSegments>

      {/* Labels (every other token to reduce clutter) */}
      {labels.map((label, i) => (
        i % 2 === 0 ? (
          <Text
            key={i}
            position={[positions[i][0], positions[i][1] + 0.12, positions[i][2]]}
            fontSize={0.05}
            color={`#${colors[i].toString(16).padStart(6, '0')}`}
            anchorX="center"
            anchorY="bottom"
            maxWidth={1}
          >
            {label === '\n' ? '\u21B5' : label}
          </Text>
        ) : null
      ))}
    </>
  );
}

/** Background floating particles for atmosphere */
function BackgroundParticles() {
  const ref = useRef<THREE.Points>(null);

  const geometry = useMemo(() => {
    const count = 200;
    const geo = new THREE.BufferGeometry();
    const pos = new Float32Array(count * 3);
    const col = new Float32Array(count * 3);

    for (let i = 0; i < count; i++) {
      pos[i * 3] = (Math.random() - 0.5) * 8;
      pos[i * 3 + 1] = (Math.random() - 0.5) * 8;
      pos[i * 3 + 2] = (Math.random() - 0.5) * 8;
      col[i * 3] = 0.15;
      col[i * 3 + 1] = 0.2;
      col[i * 3 + 2] = 0.35;
    }

    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
    return geo;
  }, []);

  useFrame(({ clock }) => {
    if (!ref.current) return;
    const t = clock.getElapsedTime() * 0.1;
    ref.current.rotation.y = t;
    ref.current.rotation.x = Math.sin(t * 0.5) * 0.1;
  });

  return (
    <points ref={ref} geometry={geometry}>
      <pointsMaterial vertexColors size={0.03} transparent opacity={0.4} sizeAttenuation />
    </points>
  );
}

/** HUD overlay within the 3D scene */
function InfoOverlay({ step, loss, tokensPerSec }: { step: number; loss: number; tokensPerSec: number }) {
  return (
    <group position={[-3, 2.2, 0]}>
      <Text fontSize={0.12} color={COLORS.cyan} anchorX="left" anchorY="top">
        {`Step ${step}`}
      </Text>
      <Text fontSize={0.1} color={COLORS.textDim} anchorX="left" anchorY="top" position={[0, -0.16, 0]}>
        {`Loss: ${loss.toFixed(4)}`}
      </Text>
      <Text fontSize={0.1} color={COLORS.textDim} anchorX="left" anchorY="top" position={[0, -0.3, 0]}>
        {`${Math.round(tokensPerSec)} tok/s`}
      </Text>
    </group>
  );
}

export function TrainingParticles({ tokenEmb, tokenizer, dModel, step, loss, tokensPerSec }: Props) {
  const { positions, colors, labels } = useMemo(() => {
    if (!tokenEmb || !tokenizer) {
      return { positions: [] as number[][], colors: [] as number[], labels: [] as string[] };
    }

    const n = tokenizer.idToToken.length;
    const projected = pca3D(tokenEmb, n, dModel);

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
        Training non avviato...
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

      <BackgroundParticles />

      <TrainingPoints
        positions={positions}
        colors={colors}
        labels={labels}
      />

      <InfoOverlay step={step} loss={loss} tokensPerSec={tokensPerSec} />

      <OrbitControls
        enableDamping
        dampingFactor={0.05}
        autoRotate
        autoRotateSpeed={0.8}
      />

      <EffectComposer>
        <Bloom
          luminanceThreshold={0.5}
          luminanceSmoothing={0.9}
          intensity={0.6}
        />
      </EffectComposer>
    </Canvas>
  );
}
