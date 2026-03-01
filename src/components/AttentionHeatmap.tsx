import { useCallback, useEffect, useRef, useState } from 'react';
import { COLORS, heatmapColor } from '../utils/colors';

interface Props {
  attentionWeights: Float32Array[][] | null; // [layer][head] each [seqLen, seqLen]
  nLayers: number;
  nHeads: number;
  tokenizer: { tokenToId: Record<string, number>; idToToken: string[] } | null;
  inputText?: string;
}

export function AttentionHeatmap({ attentionWeights, nLayers, nHeads, tokenizer, inputText }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [selectedLayer, setSelectedLayer] = useState(0);
  const [selectedHead, setSelectedHead] = useState(0);
  const [hoveredCell, setHoveredCell] = useState<{ row: number; col: number; value: number } | null>(null);

  const drawHeatmap = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas || !attentionWeights) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const layer = attentionWeights[selectedLayer];
    if (!layer) return;
    const head = layer[selectedHead];
    if (!head) return;

    const seqLen = Math.round(Math.sqrt(head.length));
    if (seqLen === 0) return;

    const cellSize = Math.min(Math.floor(400 / seqLen), 36);
    const labelSpace = 60;
    const w = cellSize * seqLen + labelSpace;
    const h = cellSize * seqLen + labelSpace;

    canvas.width = w;
    canvas.height = h;

    ctx.fillStyle = COLORS.bgCard;
    ctx.fillRect(0, 0, w, h);

    // Draw cells
    for (let r = 0; r < seqLen; r++) {
      for (let c = 0; c < seqLen; c++) {
        const val = head[r * seqLen + c];
        ctx.fillStyle = heatmapColor(val);
        ctx.fillRect(labelSpace + c * cellSize, labelSpace + r * cellSize, cellSize - 1, cellSize - 1);
      }
    }

    // Draw labels
    const chars = inputText?.match(/\S+|\n/g) || [];
    ctx.font = `${Math.min(10, cellSize - 2)}px monospace`;
    ctx.fillStyle = COLORS.textDim;
    ctx.textAlign = 'center';

    for (let i = 0; i < seqLen && i < chars.length; i++) {
      const ch = chars[i] === '\n' ? '\u21B5' : chars[i];
      // Top labels (keys)
      ctx.fillText(ch, labelSpace + i * cellSize + cellSize / 2, labelSpace - 4);
      // Left labels (queries)
      ctx.textAlign = 'right';
      ctx.fillText(ch, labelSpace - 4, labelSpace + i * cellSize + cellSize / 2 + 3);
      ctx.textAlign = 'center';
    }

    // Highlight hovered cell
    if (hoveredCell) {
      ctx.strokeStyle = COLORS.cyan;
      ctx.lineWidth = 2;
      ctx.strokeRect(
        labelSpace + hoveredCell.col * cellSize - 1,
        labelSpace + hoveredCell.row * cellSize - 1,
        cellSize + 1, cellSize + 1
      );
    }
  }, [attentionWeights, selectedLayer, selectedHead, inputText, hoveredCell]);

  useEffect(() => { drawHeatmap(); }, [drawHeatmap]);

  const handleMouseMove = useCallback((e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!attentionWeights) return;
    const canvas = canvasRef.current;
    if (!canvas) return;

    const layer = attentionWeights[selectedLayer];
    if (!layer) return;
    const head = layer[selectedHead];
    if (!head) return;

    const seqLen = Math.round(Math.sqrt(head.length));
    const cellSize = Math.min(Math.floor(400 / seqLen), 36);
    const labelSpace = 60;

    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    const col = Math.floor((x - labelSpace) / cellSize);
    const row = Math.floor((y - labelSpace) / cellSize);

    if (row >= 0 && row < seqLen && col >= 0 && col < seqLen) {
      setHoveredCell({ row, col, value: head[row * seqLen + col] });
    } else {
      setHoveredCell(null);
    }
  }, [attentionWeights, selectedLayer, selectedHead]);

  if (!attentionWeights) {
    return (
      <div className="p-4 text-center" style={{ color: COLORS.textDim }}>
        Start training to see attention patterns
      </div>
    );
  }

  return (
    <div className="p-3">
      <div className="flex gap-4 mb-3">
        <div>
          <label className="text-xs block mb-1" style={{ color: COLORS.textDim }}>Layer</label>
          <div className="flex gap-1">
            {Array.from({ length: nLayers }, (_, i) => (
              <button
                key={i}
                onClick={() => setSelectedLayer(i)}
                className="px-2 py-1 text-xs rounded font-mono"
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
                className="px-2 py-1 text-xs rounded font-mono"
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

      <div className="relative inline-block">
        <canvas
          ref={canvasRef}
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHoveredCell(null)}
          className="rounded"
          style={{ cursor: 'crosshair' }}
        />
        {hoveredCell && (
          <div
            className="absolute px-2 py-1 rounded text-xs font-mono pointer-events-none"
            style={{
              background: COLORS.bgPanel,
              color: COLORS.textBright,
              border: `1px solid ${COLORS.borderLight}`,
              top: 0, right: 0,
              boxShadow: `0 0 10px ${COLORS.accent}40`,
            }}
          >
            [{hoveredCell.row}, {hoveredCell.col}]: {hoveredCell.value.toFixed(4)}
          </div>
        )}
      </div>

      <p className="mt-2 text-xs" style={{ color: COLORS.textDim }}>
        Rows: query tokens | Columns: key tokens | Upper triangle: causal mask
      </p>
    </div>
  );
}
