import { useMemo, useState } from 'react';
import { Canvas } from '@react-three/fiber';
import { OrbitControls, Text, Line } from '@react-three/drei';
import { EffectComposer, Bloom } from '@react-three/postprocessing';
import * as THREE from 'three';
import { COLORS } from '../utils/colors';

interface Props {
  attentionWeights: Float32Array[][] | null;
  nLayers: number;
  nHeads: number;
  tokenizer: { tokenToId: Record<string, number>; idToToken: string[] } | null;
  inputText?: string;
}

function TokenSpheres({
  chars,
  seqLen,
  selectedToken,
  onSelect,
}: {
  chars: string[];
  seqLen: number;
  selectedToken: number | null;
  onSelect: (i: number | null) => void;
}) {
  const spacing = 0.5;
  const totalWidth = (seqLen - 1) * spacing;
  const startX = -totalWidth / 2;

  return (
    <>
      {Array.from({ length: seqLen }, (_, i) => {
        const x = startX + i * spacing;
        const isSelected = selectedToken === i;
        const color = isSelected ? COLORS.cyan : COLORS.accent;

        return (
          <group key={i} position={[x, 0, 0]}>
            <mesh
              onClick={() => onSelect(isSelected ? null : i)}
              onPointerOver={(e) => { e.stopPropagation(); document.body.style.cursor = 'pointer'; }}
              onPointerOut={() => { document.body.style.cursor = 'auto'; }}
            >
              <sphereGeometry args={[0.06, 16, 16]} />
              <meshStandardMaterial
                color={color}
                emissive={color}
                emissiveIntensity={isSelected ? 0.8 : 0.3}
              />
            </mesh>
            <Text
              position={[0, -0.15, 0]}
              fontSize={0.06}
              color={isSelected ? COLORS.cyan : COLORS.textDim}
              anchorX="center"
              anchorY="top"
            >
              {chars[i] === '\n' ? '\u21B5' : (chars[i] || '?')}
            </Text>
          </group>
        );
      })}
    </>
  );
}

function AttentionLines({
  weights,
  seqLen,
  selectedToken,
}: {
  weights: Float32Array;
  seqLen: number;
  selectedToken: number | null;
}) {
  const spacing = 0.5;
  const totalWidth = (seqLen - 1) * spacing;
  const startX = -totalWidth / 2;

  const lines = useMemo(() => {
    const result: { from: number; to: number; weight: number }[] = [];
    for (let qi = 0; qi < seqLen; qi++) {
      if (selectedToken !== null && selectedToken !== qi) continue;
      for (let ki = 0; ki <= qi; ki++) {
        const w = weights[qi * seqLen + ki];
        if (w > 0.05) {
          result.push({ from: qi, to: ki, weight: w });
        }
      }
    }
    return result;
  }, [weights, seqLen, selectedToken]);

  return (
    <>
      {lines.map((line, i) => {
        const x1 = startX + line.from * spacing;
        const x2 = startX + line.to * spacing;
        const midX = (x1 + x2) / 2;
        const height = Math.abs(line.from - line.to) * 0.15 + 0.1;

        // Create arc points
        const points: [number, number, number][] = [];
        const steps = 20;
        for (let s = 0; s <= steps; s++) {
          const t = s / steps;
          const x = x1 + (x2 - x1) * t;
          const y = Math.sin(t * Math.PI) * height;
          points.push([x, y, 0]);
        }

        const color = new THREE.Color(COLORS.cyan);
        const opacity = Math.min(1, line.weight * 1.5);

        return (
          <Line
            key={i}
            points={points}
            color={color}
            lineWidth={Math.max(0.5, line.weight * 4)}
            transparent
            opacity={opacity}
          />
        );
      })}
    </>
  );
}

export function AttentionArcs({ attentionWeights, nLayers, nHeads, tokenizer, inputText }: Props) {
  const [selectedLayer, setSelectedLayer] = useState(0);
  const [selectedHead, setSelectedHead] = useState(0);
  const [selectedToken, setSelectedToken] = useState<number | null>(null);

  const chars = inputText?.match(/\S+|\n/g) || [];

  const weights = useMemo(() => {
    if (!attentionWeights) return null;
    return attentionWeights[selectedLayer]?.[selectedHead] || null;
  }, [attentionWeights, selectedLayer, selectedHead]);

  const seqLen = weights ? Math.round(Math.sqrt(weights.length)) : 0;

  if (!attentionWeights) {
    return (
      <div className="h-full flex items-center justify-center" style={{ color: COLORS.textDim }}>
        Start training to see attention connections
      </div>
    );
  }

  return (
    <div className="h-full flex flex-col">
      <div className="flex gap-4 p-2" style={{ borderBottom: `1px solid ${COLORS.border}` }}>
        <div>
          <label className="text-xs block mb-1" style={{ color: COLORS.textDim }}>Layer</label>
          <div className="flex gap-1">
            {Array.from({ length: nLayers }, (_, i) => (
              <button
                key={i}
                onClick={() => setSelectedLayer(i)}
                className="px-2 py-0.5 text-xs rounded font-mono"
                style={{
                  background: selectedLayer === i ? COLORS.accent : COLORS.bgCard,
                  color: selectedLayer === i ? '#fff' : COLORS.textDim,
                  border: `1px solid ${COLORS.border}`,
                }}
              >
                {i}
              </button>
            ))}
          </div>
        </div>
        <div>
          <label className="text-xs block mb-1" style={{ color: COLORS.textDim }}>Head</label>
          <div className="flex gap-1">
            {Array.from({ length: nHeads }, (_, i) => (
              <button
                key={i}
                onClick={() => setSelectedHead(i)}
                className="px-2 py-0.5 text-xs rounded font-mono"
                style={{
                  background: selectedHead === i ? COLORS.cyan : COLORS.bgCard,
                  color: selectedHead === i ? '#000' : COLORS.textDim,
                  border: `1px solid ${COLORS.border}`,
                }}
              >
                {i}
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="flex-1">
        <Canvas
          camera={{ position: [0, 0.8, 3], fov: 40 }}
          style={{ background: COLORS.bg }}
        >
          <ambientLight intensity={0.4} />
          <pointLight position={[5, 5, 5]} intensity={0.6} />

          {weights && (
            <>
              <TokenSpheres
                chars={chars}
                seqLen={seqLen}
                selectedToken={selectedToken}
                onSelect={setSelectedToken}
              />
              <AttentionLines
                weights={weights}
                seqLen={seqLen}
                selectedToken={selectedToken}
              />
            </>
          )}

          <OrbitControls enableDamping dampingFactor={0.05} />

          <EffectComposer>
            <Bloom luminanceThreshold={0.5} intensity={0.3} />
          </EffectComposer>
        </Canvas>
      </div>

      <p className="p-2 text-xs" style={{ color: COLORS.textDim }}>
        Click a token to isolate its attention connections. Arc height = distance, thickness = weight.
      </p>
    </div>
  );
}
