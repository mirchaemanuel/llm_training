import { useMemo } from 'react';
import { Canvas } from '@react-three/fiber';
import { OrbitControls, Text, Line, RoundedBox } from '@react-three/drei';
import { EffectComposer, Bloom } from '@react-three/postprocessing';
import * as THREE from 'three';
import { COLORS } from '../utils/colors';

interface Props {
  nLayers: number;
  nHeads: number;
  dModel: number;
  dFF: number;
  inputText?: string;
  attentionWeights: Float32Array[][] | null;
}

function TransformerBlock({
  layerIndex,
  yOffset,
  dModel,
  dFF,
  nHeads,
  attnWeights,
  chars,
}: {
  layerIndex: number;
  yOffset: number;
  dModel: number;
  dFF: number;
  nHeads: number;
  attnWeights?: Float32Array[];
  chars: string[];
}) {
  const blockHeight = 1.8;
  const blockWidth = 3;
  const blockDepth = 0.8;

  return (
    <group position={[0, yOffset, 0]}>
      {/* Layer background */}
      <RoundedBox
        args={[blockWidth, blockHeight, blockDepth]}
        radius={0.05}
        smoothness={4}
      >
        <meshStandardMaterial
          color={COLORS.bgCard}
          transparent
          opacity={0.3}
          side={THREE.DoubleSide}
        />
      </RoundedBox>

      {/* Layer label */}
      <Text
        position={[-blockWidth / 2 - 0.15, 0, blockDepth / 2]}
        fontSize={0.1}
        color={COLORS.textDim}
        anchorX="right"
        rotation={[0, 0, Math.PI / 2]}
      >
        Layer {layerIndex}
      </Text>

      {/* Attention section (lower half) */}
      <group position={[0, 0.35, 0]}>
        <Text position={[0, 0.35, blockDepth / 2 + 0.01]} fontSize={0.08} color={COLORS.cyan}>
          Multi-Head Attention (h={nHeads})
        </Text>

        {/* Head indicators */}
        {Array.from({ length: nHeads }, (_, h) => {
          const x = (h - (nHeads - 1) / 2) * 0.5;
          return (
            <mesh key={h} position={[x, 0.1, 0]}>
              <boxGeometry args={[0.35, 0.15, 0.15]} />
              <meshStandardMaterial
                color={COLORS.cyan}
                emissive={COLORS.cyan}
                emissiveIntensity={0.3}
                transparent
                opacity={0.6}
              />
            </mesh>
          );
        })}

        {/* Simplified attention connections visualization */}
        {attnWeights && chars.length > 0 && (
          <group position={[0, -0.1, 0.3]}>
            {chars.slice(0, 8).map((_, i) => {
              const x = (i - Math.min(chars.length, 8) / 2) * 0.25 + 0.125;
              return (
                <mesh key={i} position={[x, 0, 0]}>
                  <sphereGeometry args={[0.03, 8, 8]} />
                  <meshStandardMaterial
                    color={COLORS.accent}
                    emissive={COLORS.accent}
                    emissiveIntensity={0.5}
                  />
                </mesh>
              );
            })}
          </group>
        )}
      </group>

      {/* FFN section (upper half) */}
      <group position={[0, -0.35, 0]}>
        <Text position={[0, 0.2, blockDepth / 2 + 0.01]} fontSize={0.08} color={COLORS.green}>
          Feed-Forward (d={dModel} → {dFF} → {dModel})
        </Text>

        {/* Expansion visualization */}
        <group position={[0, -0.05, 0]}>
          {/* Input (narrow) */}
          <mesh position={[-0.6, 0, 0]}>
            <boxGeometry args={[0.1, 0.25, 0.1]} />
            <meshStandardMaterial color={COLORS.accent} transparent opacity={0.6} />
          </mesh>
          {/* Expanded (wide) */}
          <mesh position={[0, 0, 0]}>
            <boxGeometry args={[0.1, 0.5, 0.1]} />
            <meshStandardMaterial
              color={COLORS.green}
              emissive={COLORS.green}
              emissiveIntensity={0.3}
              transparent opacity={0.6}
            />
          </mesh>
          {/* Output (narrow again) */}
          <mesh position={[0.6, 0, 0]}>
            <boxGeometry args={[0.1, 0.25, 0.1]} />
            <meshStandardMaterial color={COLORS.accent} transparent opacity={0.6} />
          </mesh>

          {/* Connection lines */}
          <Line
            points={[[-0.55, 0, 0], [-0.05, 0, 0]]}
            color={COLORS.textDim}
            lineWidth={1}
            dashed
            dashSize={0.05}
            gapSize={0.03}
          />
          <Line
            points={[[0.05, 0, 0], [0.55, 0, 0]]}
            color={COLORS.textDim}
            lineWidth={1}
            dashed
            dashSize={0.05}
            gapSize={0.03}
          />
        </group>
      </group>

      {/* Residual connection (bypass line) */}
      <Line
        points={[
          [blockWidth / 2 + 0.1, -blockHeight / 2, 0],
          [blockWidth / 2 + 0.1, blockHeight / 2, 0],
        ]}
        color={COLORS.orange}
        lineWidth={1.5}
        dashed
        dashSize={0.08}
        gapSize={0.04}
      />
      <Text
        position={[blockWidth / 2 + 0.2, 0, 0]}
        fontSize={0.06}
        color={COLORS.orange}
        anchorX="left"
        rotation={[0, 0, Math.PI / 2]}
      >
        residual
      </Text>
    </group>
  );
}

export function TransformerFlow({ nLayers, nHeads, dModel, dFF, inputText, attentionWeights }: Props) {
  const chars = inputText?.match(/\S+|\n/g) || [];
  const layerSpacing = 2.2;
  const totalHeight = (nLayers - 1) * layerSpacing;

  return (
    <Canvas
      camera={{ position: [0, totalHeight / 2, 5], fov: 45 }}
      style={{ background: COLORS.bg }}
    >
      <ambientLight intensity={0.4} />
      <pointLight position={[5, 10, 5]} intensity={0.6} />
      <directionalLight position={[-3, 5, 3]} intensity={0.3} />

      {/* Input tokens at bottom */}
      <group position={[0, -1.5, 0]}>
        <Text position={[0, -0.3, 0]} fontSize={0.1} color={COLORS.textDim}>
          Input Tokens
        </Text>
        {chars.slice(0, 10).map((ch, i) => {
          const x = (i - Math.min(chars.length, 10) / 2) * 0.3 + 0.15;
          return (
            <group key={i} position={[x, 0, 0]}>
              <mesh>
                <boxGeometry args={[0.2, 0.2, 0.2]} />
                <meshStandardMaterial
                  color={COLORS.accent}
                  emissive={COLORS.accent}
                  emissiveIntensity={0.4}
                />
              </mesh>
              <Text position={[0, -0.15, 0.15]} fontSize={0.06} color={COLORS.textBright}>
                {ch === '\n' ? '\u21B5' : ch}
              </Text>
            </group>
          );
        })}

        {/* Arrow up */}
        <Line
          points={[[0, 0.2, 0], [0, 0.6, 0]]}
          color={COLORS.textDim}
          lineWidth={1}
        />
      </group>

      {/* Embedding label */}
      <group position={[0, -0.5, 0]}>
        <Text position={[0, 0, 0]} fontSize={0.09} color={COLORS.purple}>
          Token Embedding + Positional Encoding
        </Text>
      </group>

      {/* Transformer blocks */}
      {Array.from({ length: nLayers }, (_, l) => (
        <TransformerBlock
          key={l}
          layerIndex={l}
          yOffset={l * layerSpacing + 0.5}
          dModel={dModel}
          dFF={dFF}
          nHeads={nHeads}
          attnWeights={attentionWeights?.[l]}
          chars={chars}
        />
      ))}

      {/* Arrows between layers */}
      {Array.from({ length: nLayers - 1 }, (_, i) => (
        <Line
          key={i}
          points={[
            [0, i * layerSpacing + 0.5 + 0.9, 0],
            [0, (i + 1) * layerSpacing + 0.5 - 0.9, 0],
          ]}
          color={COLORS.textDim}
          lineWidth={1}
        />
      ))}

      {/* Output at top */}
      <group position={[0, totalHeight + 2, 0]}>
        <Text position={[0, 0.3, 0]} fontSize={0.09} color={COLORS.textDim}>
          Layer Norm → Softmax → Probabilities
        </Text>
        <mesh>
          <boxGeometry args={[2, 0.3, 0.3]} />
          <meshStandardMaterial
            color={COLORS.purple}
            emissive={COLORS.purple}
            emissiveIntensity={0.3}
            transparent
            opacity={0.5}
          />
        </mesh>
      </group>

      <OrbitControls
        enableDamping
        dampingFactor={0.05}
        target={[0, totalHeight / 2, 0]}
      />

      <EffectComposer>
        <Bloom luminanceThreshold={0.5} intensity={0.3} />
      </EffectComposer>
    </Canvas>
  );
}
