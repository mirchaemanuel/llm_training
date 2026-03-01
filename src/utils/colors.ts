// ─── Design system palette ───

export const COLORS = {
  bg: '#06060c',
  bgLight: '#0a0a18',
  bgPanel: '#0d0d1a',
  bgCard: '#111128',
  border: '#1a1a3a',
  borderLight: '#252550',

  text: '#c8d0e8',
  textDim: '#6a7090',
  textBright: '#e8ecf8',

  accent: '#4a8ade',
  accentBright: '#6aa4f0',
  cyan: '#40c8e0',
  cyanDim: '#205868',
  green: '#40d89c',
  greenDim: '#1a4a38',
  red: '#e05858',
  redDim: '#4a1a1a',
  orange: '#e8a040',
  purple: '#9a6ae0',
  yellow: '#e0d040',
} as const;

// ─── Token type coloring (word-level) ───

const ARTICLES = new Set(['il', 'lo', 'la', 'i', 'gli', 'le', 'un', 'una', 'uno']);
const PREPOSITIONS = new Set(['di', 'a', 'da', 'in', 'con', 'su', 'per', 'tra', 'fra', 'al', 'del', 'nel', 'sul', 'dal', 'alla', 'delle', 'nella', 'sulle', 'dello']);
const CONJUNCTIONS = new Set(['e', 'o', 'ma', 'poi', 'che']);

export function tokenColor(word: string): string {
  if (word === '\n') return COLORS.textDim;
  const w = word.toLowerCase();
  if (ARTICLES.has(w)) return COLORS.purple;
  if (PREPOSITIONS.has(w)) return COLORS.orange;
  if (CONJUNCTIONS.has(w)) return COLORS.yellow;
  // Verbs tend to end in -a, -e, -o, -no, -re but let's just color nouns/verbs by alternating
  return COLORS.cyan;
}

export function tokenColorHex(word: string): number {
  const hex = tokenColor(word);
  return parseInt(hex.slice(1), 16);
}

// ─── Heatmap color (blue → white → red) ───

export function heatmapColor(value: number): string {
  // value in [0, 1]
  const v = Math.max(0, Math.min(1, value));
  if (v < 0.5) {
    const t = v * 2;
    const r = Math.round(10 + t * 60);
    const g = Math.round(10 + t * 40);
    const b = Math.round(30 + t * 200);
    return `rgb(${r},${g},${b})`;
  } else {
    const t = (v - 0.5) * 2;
    const r = Math.round(70 + t * 185);
    const g = Math.round(50 + t * 100);
    const b = Math.round(230 - t * 130);
    return `rgb(${r},${g},${b})`;
  }
}

// ─── Confidence color (low → high) ───

export function confidenceColor(prob: number): string {
  const v = Math.max(0, Math.min(1, prob));
  if (v < 0.3) return COLORS.red;
  if (v < 0.6) return COLORS.orange;
  if (v < 0.8) return COLORS.yellow;
  return COLORS.green;
}
