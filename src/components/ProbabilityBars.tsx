import { COLORS } from '../utils/colors';

interface Props {
  distribution: { token: string; prob: number }[];
  maxItems?: number;
}

export function ProbabilityBars({ distribution, maxItems = 15 }: Props) {
  if (!distribution.length) {
    return (
      <div className="p-4 text-center" style={{ color: COLORS.textDim }}>
        Type a seed text and click "Get Probs" to see output distribution
      </div>
    );
  }

  const top = distribution.slice(0, maxItems);
  const maxProb = top[0]?.prob || 1;

  return (
    <div className="p-3 space-y-1">
      {top.map((item, i) => {
        const width = (item.prob / maxProb) * 100;
        const displayToken = item.token === '\n' ? '\\n' : item.token;

        const barColor = i === 0 ? COLORS.cyan
          : i < 3 ? COLORS.accent
          : COLORS.accentBright + '80';

        return (
          <div key={i} className="flex items-center gap-2">
            <span
              className="font-mono text-xs w-16 text-right shrink-0 truncate"
              style={{ color: COLORS.textBright }}
            >
              {displayToken}
            </span>
            <div className="flex-1 h-4 rounded overflow-hidden" style={{ background: COLORS.bgCard }}>
              <div
                className="h-full rounded transition-all duration-300"
                style={{
                  width: `${width}%`,
                  background: barColor,
                  boxShadow: i === 0 ? `0 0 8px ${COLORS.cyan}60` : 'none',
                }}
              />
            </div>
            <span
              className="font-mono text-xs w-14 text-right shrink-0"
              style={{ color: COLORS.textDim }}
            >
              {(item.prob * 100).toFixed(1)}%
            </span>
          </div>
        );
      })}
    </div>
  );
}
