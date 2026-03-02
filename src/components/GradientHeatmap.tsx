import { useMemo } from 'react';
import { COLORS } from '../utils/colors';

interface Props {
  gradientNorms: number[] | null;
  nLayers: number;
}

interface ParamRow {
  label: string;
  group: string;
  value: number;
}

const PARAMS_PER_LAYER = 16;

const LAYER_PARAM_NAMES = [
  'ln1 \u03B3', 'ln1 \u03B2',
  'Wq', 'Wk', 'Wv',
  'Bq', 'Bk', 'Bv',
  'Wo', 'Bo',
  'ln2 \u03B3', 'ln2 \u03B2',
  'W1', 'B1', 'W2', 'B2',
];

function normColor(value: number, maxVal: number): string {
  if (maxVal <= 0) return COLORS.bgCard;
  const t = Math.min(1, value / maxVal);
  // Dark (near zero) to bright cyan/accent
  const r = Math.round(6 + t * 68);
  const g = Math.round(6 + t * 190);
  const b = Math.round(24 + t * 200);
  return `rgb(${r},${g},${b})`;
}

function formatNorm(v: number): string {
  if (v === 0) return '0';
  if (v < 0.001) return v.toExponential(1);
  if (v < 1) return v.toFixed(3);
  if (v < 100) return v.toFixed(2);
  return v.toFixed(0);
}

export function GradientHeatmap({ gradientNorms, nLayers }: Props) {
  const { rows, maxNorm, groups } = useMemo(() => {
    if (!gradientNorms || gradientNorms.length === 0) {
      return { rows: [], maxNorm: 0, groups: [] };
    }

    const result: ParamRow[] = [];

    // Global params: tokenEmb [0], posEmb [1]
    result.push({ label: 'Token Emb', group: 'Embedding', value: gradientNorms[0] });
    result.push({ label: 'Pos Emb', group: 'Embedding', value: gradientNorms[1] });

    // Per-layer params
    for (let l = 0; l < nLayers; l++) {
      const offset = 2 + l * PARAMS_PER_LAYER;
      for (let p = 0; p < PARAMS_PER_LAYER; p++) {
        const idx = offset + p;
        const value = idx < gradientNorms.length ? gradientNorms[idx] : 0;
        result.push({
          label: `L${l} ${LAYER_PARAM_NAMES[p]}`,
          group: `Layer ${l}`,
          value,
        });
      }
    }

    // Final layer norm: lnfGamma, lnfBeta
    const finalOffset = 2 + nLayers * PARAMS_PER_LAYER;
    if (finalOffset < gradientNorms.length) {
      result.push({ label: 'LN final \u03B3', group: 'Output', value: gradientNorms[finalOffset] });
    }
    if (finalOffset + 1 < gradientNorms.length) {
      result.push({ label: 'LN final \u03B2', group: 'Output', value: gradientNorms[finalOffset + 1] });
    }

    const maxVal = result.reduce((m, r) => Math.max(m, r.value), 0);

    // Collect unique groups in order
    const seen = new Set<string>();
    const groupList: string[] = [];
    for (const r of result) {
      if (!seen.has(r.group)) {
        seen.add(r.group);
        groupList.push(r.group);
      }
    }

    return { rows: result, maxNorm: maxVal, groups: groupList };
  }, [gradientNorms, nLayers]);

  if (!gradientNorms || gradientNorms.length === 0) {
    return (
      <div className="p-4 text-center text-xs" style={{ color: COLORS.textDim }}>
        Non attivo &mdash; avvia il training per visualizzare i gradienti.
      </div>
    );
  }

  return (
    <div className="p-3 flex flex-col gap-2">
      {/* Header */}
      <div className="flex items-center justify-between">
        <span className="text-xs" style={{ color: COLORS.textDim }}>
          Norma L2 gradienti per parametro
        </span>
        <span className="text-xs font-mono" style={{ color: COLORS.cyan }}>
          max: {formatNorm(maxNorm)}
        </span>
      </div>

      {/* Heatmap grid grouped by layer */}
      <div
        className="rounded overflow-hidden"
        style={{
          background: COLORS.bgCard,
          border: `1px solid ${COLORS.border}`,
        }}
      >
        {groups.map((group) => {
          const groupRows = rows.filter((r) => r.group === group);
          return (
            <div key={group}>
              {/* Group header */}
              <div
                className="px-2 py-1 text-xs font-medium"
                style={{
                  background: COLORS.bgLight,
                  color: COLORS.textDim,
                  borderBottom: `1px solid ${COLORS.border}`,
                }}
              >
                {group}
              </div>

              {/* Param rows */}
              <div className="grid" style={{ gridTemplateColumns: '100px 1fr 60px' }}>
                {groupRows.map((row, i) => {
                  const bg = normColor(row.value, maxNorm);
                  const barWidth = maxNorm > 0 ? (row.value / maxNorm) * 100 : 0;
                  return (
                    <div
                      key={`${group}-${i}`}
                      className="contents"
                      style={{ fontSize: '10px' }}
                    >
                      {/* Label */}
                      <div
                        className="px-2 py-0.5 font-mono truncate"
                        style={{
                          color: COLORS.text,
                          borderBottom: `1px solid ${COLORS.border}10`,
                        }}
                      >
                        {row.label}
                      </div>

                      {/* Bar cell */}
                      <div
                        className="relative py-0.5"
                        style={{
                          borderBottom: `1px solid ${COLORS.border}10`,
                        }}
                      >
                        <div
                          className="h-full rounded-r"
                          style={{
                            width: `${barWidth}%`,
                            background: bg,
                            minHeight: '14px',
                            transition: 'width 0.3s ease-out',
                          }}
                        />
                      </div>

                      {/* Value */}
                      <div
                        className="px-2 py-0.5 font-mono text-right"
                        style={{
                          color: row.value > maxNorm * 0.7 ? COLORS.textBright : COLORS.textDim,
                          borderBottom: `1px solid ${COLORS.border}10`,
                        }}
                      >
                        {formatNorm(row.value)}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          );
        })}
      </div>

      {/* Color scale legend */}
      <div className="flex items-center gap-2 text-xs" style={{ color: COLORS.textDim }}>
        <span>0</span>
        <div
          className="flex-1 h-2 rounded"
          style={{
            background: `linear-gradient(to right, ${COLORS.bgCard}, ${normColor(maxNorm * 0.5, maxNorm)}, ${normColor(maxNorm, maxNorm)})`,
            border: `1px solid ${COLORS.border}`,
          }}
        />
        <span>{formatNorm(maxNorm)}</span>
      </div>
    </div>
  );
}
