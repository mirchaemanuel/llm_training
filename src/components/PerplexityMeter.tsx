import { useState, useMemo } from 'react';
import { COLORS } from '../utils/colors';

interface Props {
  perplexityData: { word: string; perplexity: number; logProb: number }[] | null;
  onComputePerplexity: (text: string) => void;
  modelReady: boolean;
}

function perplexityColor(perplexity: number): string {
  if (perplexity < 2) return COLORS.green;
  if (perplexity < 5) return COLORS.yellow;
  if (perplexity < 20) return COLORS.orange;
  return COLORS.red;
}

function perplexityLabel(perplexity: number): string {
  if (perplexity < 2) return 'Atteso';
  if (perplexity < 5) return 'Plausibile';
  if (perplexity < 20) return 'Sorpreso';
  return 'Molto sorpreso';
}

export function PerplexityMeter({ perplexityData, onComputePerplexity, modelReady }: Props) {
  const [text, setText] = useState('');
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);

  const avgPerplexity = useMemo(() => {
    if (!perplexityData || perplexityData.length === 0) return null;
    const sum = perplexityData.reduce((acc, d) => acc + d.perplexity, 0);
    return sum / perplexityData.length;
  }, [perplexityData]);

  const handleCompute = () => {
    const trimmed = text.trim();
    if (trimmed.length > 0) {
      onComputePerplexity(trimmed);
    }
  };

  return (
    <div className="p-3 flex flex-col gap-3">
      {/* Input area */}
      <div className="flex flex-col gap-2">
        <textarea
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Scrivi o incolla del testo italiano qui..."
          rows={3}
          className="w-full rounded px-3 py-2 text-sm font-mono resize-none outline-none"
          style={{
            background: COLORS.bgCard,
            color: COLORS.text,
            border: `1px solid ${COLORS.border}`,
          }}
        />
        <button
          onClick={handleCompute}
          disabled={!modelReady || text.trim().length === 0}
          className="self-start px-4 py-1.5 rounded text-sm font-medium transition-colors"
          style={{
            background: modelReady && text.trim().length > 0 ? COLORS.accent : COLORS.border,
            color: modelReady && text.trim().length > 0 ? COLORS.textBright : COLORS.textDim,
            cursor: modelReady && text.trim().length > 0 ? 'pointer' : 'not-allowed',
          }}
        >
          Calcola Perplexity
        </button>
      </div>

      {/* Results */}
      {perplexityData && perplexityData.length > 0 ? (
        <div className="flex flex-col gap-3">
          {/* Average perplexity bar */}
          <div
            className="flex items-center justify-between px-3 py-2 rounded"
            style={{
              background: COLORS.bgCard,
              border: `1px solid ${COLORS.border}`,
            }}
          >
            <span className="text-xs" style={{ color: COLORS.textDim }}>
              Perplexity media
            </span>
            <span
              className="text-sm font-mono font-bold"
              style={{ color: perplexityColor(avgPerplexity!) }}
            >
              {avgPerplexity!.toFixed(2)}
            </span>
          </div>

          {/* Colored text display */}
          <div
            className="p-3 rounded font-mono text-sm leading-loose min-h-[60px] relative"
            style={{
              background: COLORS.bgCard,
              border: `1px solid ${COLORS.border}`,
            }}
          >
            {perplexityData.map((d, i) => {
              const color = perplexityColor(d.perplexity);
              const isHovered = hoveredIdx === i;
              return (
                <span
                  key={i}
                  className="relative inline-block cursor-default"
                  style={{
                    color,
                    textShadow: isHovered ? `0 0 8px ${color}80` : 'none',
                    background: isHovered ? `${color}18` : 'transparent',
                    borderRadius: '2px',
                    padding: '0 1px',
                    transition: 'background 0.15s',
                  }}
                  onMouseEnter={() => setHoveredIdx(i)}
                  onMouseLeave={() => setHoveredIdx(null)}
                >
                  {d.word === '\n' ? '\u21B5\n' : (i > 0 ? ' ' : '') + d.word}

                  {/* Tooltip */}
                  {isHovered && (
                    <span
                      className="absolute bottom-full left-1/2 -translate-x-1/2 mb-1 px-2 py-1 rounded text-xs whitespace-nowrap z-10 pointer-events-none"
                      style={{
                        background: COLORS.bgPanel,
                        border: `1px solid ${COLORS.borderLight}`,
                        color: COLORS.textBright,
                        boxShadow: `0 4px 12px ${COLORS.bg}cc`,
                      }}
                    >
                      <span style={{ color: COLORS.textDim }}>PPL: </span>
                      <span style={{ color }}>{d.perplexity.toFixed(2)}</span>
                      <span style={{ color: COLORS.textDim }}> &middot; logP: </span>
                      <span style={{ color: COLORS.cyan }}>{d.logProb.toFixed(3)}</span>
                      <span style={{ color: COLORS.textDim }}> &middot; </span>
                      <span style={{ color }}>{perplexityLabel(d.perplexity)}</span>
                    </span>
                  )}
                </span>
              );
            })}
          </div>

          {/* Legend */}
          <div className="flex gap-3 flex-wrap text-xs" style={{ color: COLORS.textDim }}>
            <span>
              <span style={{ color: COLORS.green }}>&#9632;</span> PPL &lt; 2 (atteso)
            </span>
            <span>
              <span style={{ color: COLORS.yellow }}>&#9632;</span> PPL 2-5 (plausibile)
            </span>
            <span>
              <span style={{ color: COLORS.orange }}>&#9632;</span> PPL 5-20 (sorpreso)
            </span>
            <span>
              <span style={{ color: COLORS.red }}>&#9632;</span> PPL &gt; 20 (molto sorpreso)
            </span>
          </div>
        </div>
      ) : (
        <div
          className="p-4 rounded text-center text-xs"
          style={{
            background: COLORS.bgCard,
            border: `1px solid ${COLORS.border}`,
            color: COLORS.textDim,
          }}
        >
          {!modelReady ? (
            <>Addestra il modello prima di calcolare la perplexity.</>
          ) : (
            <>
              Inserisci del testo e premi <strong>Calcola Perplexity</strong> per vedere quanto
              il modello si aspettava ogni parola. Colori piu caldi = piu sorpresa.
            </>
          )}
        </div>
      )}
    </div>
  );
}
