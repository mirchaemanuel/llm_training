import { COLORS, confidenceColor } from '../utils/colors';

interface Props {
  seed: string;
  generatedText: string;
  generatedProbs: number[][];
  generatedTokens: number[];
  tokenizer: { tokenToId: Record<string, number>; idToToken: string[] } | null;
}

export function GenerationView({ seed, generatedText, generatedProbs, generatedTokens, tokenizer }: Props) {
  if (!generatedText || !tokenizer) {
    return (
      <div className="p-4 text-center" style={{ color: COLORS.textDim }}>
        Generate text to see results here
      </div>
    );
  }

  // Map each generated token ID to its word
  const genWords = generatedTokens.map(id => tokenizer.idToToken[id] ?? '?');

  return (
    <div className="p-3">
      {/* Seed text */}
      <div className="mb-2">
        <span className="text-xs" style={{ color: COLORS.textDim }}>Seed: </span>
        <span className="font-mono text-sm" style={{ color: COLORS.textDim }}>
          {seed}
        </span>
      </div>

      {/* Generated words with confidence coloring */}
      <div
        className="p-3 rounded font-mono text-sm leading-relaxed min-h-[60px]"
        style={{ background: COLORS.bgCard, border: `1px solid ${COLORS.border}` }}
      >
        <span style={{ color: COLORS.textDim }}>{seed} </span>
        {genWords.map((word, i) => {
          const prob = generatedProbs[i]?.[generatedTokens[i]] ?? 0;
          const color = confidenceColor(prob);

          return (
            <span
              key={i}
              style={{
                color,
                textShadow: prob > 0.8 ? `0 0 6px ${color}80` : 'none',
              }}
              title={`"${word}" p=${(prob * 100).toFixed(1)}%`}
            >
              {word === '\n' ? '\u21B5\n' : (i > 0 || true ? ' ' : '') + word}
            </span>
          );
        })}
      </div>

      {/* Top alternatives for each generated token */}
      <div className="mt-3 overflow-x-auto">
        <div className="flex gap-px">
          {genWords.slice(0, 20).map((word, i) => {
            const probs = generatedProbs[i];
            if (!probs) return null;

            // Get top-3 alternatives
            const sorted = Array.from(probs)
              .map((p, idx) => ({ p, w: tokenizer.idToToken[idx] }))
              .sort((a, b) => b.p - a.p)
              .slice(0, 3);

            return (
              <div
                key={i}
                className="flex flex-col items-center rounded px-1.5 py-0.5"
                style={{
                  background: COLORS.bgCard,
                  minWidth: '40px',
                  fontSize: '8px',
                }}
              >
                {sorted.map((alt, j) => (
                  <span
                    key={j}
                    className="font-mono truncate max-w-[60px]"
                    style={{
                      color: j === 0 ? COLORS.textBright : COLORS.textDim,
                      opacity: 1 - j * 0.3,
                    }}
                  >
                    {alt.w === '\n' ? '\u21B5' : alt.w}
                  </span>
                ))}
              </div>
            );
          })}
        </div>
        <p className="mt-1 text-xs" style={{ color: COLORS.textDim }}>
          Top-3 alternative per posizione (primi 20 token)
        </p>
      </div>

      {/* Legend */}
      <div className="mt-3 flex gap-3 text-xs" style={{ color: COLORS.textDim }}>
        <span><span style={{ color: COLORS.green }}>■</span> Alta confidenza (&gt;80%)</span>
        <span><span style={{ color: COLORS.yellow }}>■</span> Media (60-80%)</span>
        <span><span style={{ color: COLORS.orange }}>■</span> Bassa (30-60%)</span>
        <span><span style={{ color: COLORS.red }}>■</span> Molto bassa (&lt;30%)</span>
      </div>
    </div>
  );
}
