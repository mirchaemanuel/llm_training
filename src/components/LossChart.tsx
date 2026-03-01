import { useMemo } from 'react';
import { COLORS } from '../utils/colors';

interface Props {
  data: number[];
  width?: number;
  height?: number;
}

export function LossChart({ data, width = 280, height = 80 }: Props) {
  const svgContent = useMemo(() => {
    if (data.length < 2) return null;

    const padding = { top: 4, right: 4, bottom: 16, left: 32 };
    const w = width - padding.left - padding.right;
    const h = height - padding.top - padding.bottom;

    const minVal = Math.min(...data);
    const maxVal = Math.max(...data);
    const range = maxVal - minVal || 1;

    const points = data.map((v, i) => {
      const x = padding.left + (i / (data.length - 1)) * w;
      const y = padding.top + (1 - (v - minVal) / range) * h;
      return `${x},${y}`;
    });

    const pathD = `M ${points.join(' L ')}`;

    // Gradient area
    const areaD = `${pathD} L ${padding.left + w},${padding.top + h} L ${padding.left},${padding.top + h} Z`;

    return (
      <>
        <defs>
          <linearGradient id="lossGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={COLORS.accent} stopOpacity="0.3" />
            <stop offset="100%" stopColor={COLORS.accent} stopOpacity="0.02" />
          </linearGradient>
        </defs>
        <path d={areaD} fill="url(#lossGrad)" />
        <path d={pathD} fill="none" stroke={COLORS.accent} strokeWidth="1.5" />
        {/* Axis labels */}
        <text x={padding.left - 2} y={padding.top + 8} fill={COLORS.textDim} fontSize="8" textAnchor="end">
          {maxVal.toFixed(2)}
        </text>
        <text x={padding.left - 2} y={padding.top + h} fill={COLORS.textDim} fontSize="8" textAnchor="end">
          {minVal.toFixed(2)}
        </text>
        <text x={padding.left + w} y={padding.top + h + 12} fill={COLORS.textDim} fontSize="8" textAnchor="end">
          {data.length}
        </text>
      </>
    );
  }, [data, width, height]);

  return (
    <div className="rounded" style={{ background: COLORS.bgCard, border: `1px solid ${COLORS.border}` }}>
      <svg width={width} height={height} style={{ display: 'block' }}>
        {svgContent || (
          <text x={width / 2} y={height / 2} fill={COLORS.textDim} fontSize="10" textAnchor="middle">
            Waiting for data...
          </text>
        )}
      </svg>
    </div>
  );
}
