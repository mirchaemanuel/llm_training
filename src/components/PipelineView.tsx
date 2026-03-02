import { useState, useCallback, useRef, useEffect } from 'react';
import { COLORS, tokenColor, heatmapColor, confidenceColor } from '../utils/colors';
import type { ForwardPassResult, StreamingToken, ForwardPassAtResult } from '../worker/training.worker';
import type { Sonification } from '../hooks/useSonification';

interface Props {
  forwardPassData: ForwardPassResult | null;
  onRun: (text: string) => void;
  onGenerateStreaming: (seed: string, maxLen: number, temperature: number, topK: number) => void;
  onForwardPassAt: (tokenIds: number[], position: number) => void;
  onGenerateFromBranch: (seedIds: number[], branchPosition: number, altTokenId: number, maxLen: number, temperature: number, topK: number) => void;
  onAutocomplete: (text: string) => void;
  autocompleteSuggestions: { word: string; prob: number }[];
  streamingTokens: StreamingToken[];
  isGenerating: boolean;
  inspectedAttention: ForwardPassAtResult | null;
  branchTokens: StreamingToken[];
  isBranching: boolean;
  generatedText: string;
  generatedProbs: number[][];
  generatedTokens: number[];
  tokenizer: { tokenToId: Record<string, number>; idToToken: string[] } | null;
  modelReady: boolean;
  nLayers: number;
  nHeads: number;
  sonification: Sonification;
}

/** A single step card in the pipeline */
function StepCard({
  step,
  title,
  description,
  active,
  children,
}: {
  step: number;
  title: string;
  description: string;
  active: boolean;
  children: React.ReactNode;
}) {
  return (
    <div
      className="rounded-lg overflow-hidden transition-all duration-500"
      style={{
        background: COLORS.bgCard,
        border: `1px solid ${active ? COLORS.cyan + '80' : COLORS.border}`,
        boxShadow: active ? `0 0 20px ${COLORS.cyan}15` : 'none',
        opacity: active ? 1 : 0.4,
        transform: active ? 'scale(1)' : 'scale(0.98)',
      }}
    >
      <div
        className="flex items-center gap-3 px-4 py-2.5"
        style={{ borderBottom: `1px solid ${COLORS.border}` }}
      >
        <div
          className="w-6 h-6 rounded-full flex items-center justify-center text-xs font-bold shrink-0"
          style={{
            background: active ? COLORS.cyan : COLORS.border,
            color: active ? '#000' : COLORS.textDim,
          }}
        >
          {step}
        </div>
        <div>
          <h3 className="text-sm font-bold" style={{ color: active ? COLORS.textBright : COLORS.textDim }}>
            {title}
          </h3>
          <p className="text-[10px]" style={{ color: COLORS.textDim }}>{description}</p>
        </div>
      </div>
      <div className="p-4">{children}</div>
    </div>
  );
}

/** Mini attention heatmap for the pipeline */
function MiniHeatmap({
  weights,
  seqLen,
  tokens,
}: {
  weights: number[];
  seqLen: number;
  tokens: { token: string; id: number }[] | string[];
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const cellSize = Math.min(Math.floor(280 / seqLen), 28);
    const labelSpace = 50;
    const w = cellSize * seqLen + labelSpace;
    const h = cellSize * seqLen + labelSpace;
    canvas.width = w;
    canvas.height = h;

    ctx.fillStyle = COLORS.bgCard;
    ctx.fillRect(0, 0, w, h);

    for (let r = 0; r < seqLen; r++) {
      for (let c = 0; c < seqLen; c++) {
        const val = weights[r * seqLen + c];
        ctx.fillStyle = heatmapColor(val);
        ctx.fillRect(labelSpace + c * cellSize, labelSpace + r * cellSize, cellSize - 1, cellSize - 1);
      }
    }

    ctx.font = `${Math.min(8, cellSize - 2)}px monospace`;
    ctx.fillStyle = COLORS.textDim;
    ctx.textAlign = 'center';
    for (let i = 0; i < seqLen && i < tokens.length; i++) {
      const tok = tokens[i];
      const label = typeof tok === 'string'
        ? (tok === '\n' ? '\u21B5' : tok.slice(0, 4))
        : (tok.token === '\n' ? '\u21B5' : tok.token.slice(0, 4));
      ctx.save();
      ctx.translate(labelSpace + i * cellSize + cellSize / 2, labelSpace - 4);
      ctx.rotate(-Math.PI / 4);
      ctx.fillText(label, 0, 0);
      ctx.restore();
      ctx.textAlign = 'right';
      ctx.fillText(label, labelSpace - 3, labelSpace + i * cellSize + cellSize / 2 + 3);
      ctx.textAlign = 'center';
    }
  }, [weights, seqLen, tokens]);

  return <canvas ref={canvasRef} className="rounded" />;
}

/** Mini probability bar for last streaming token */
function MiniProbBar({ topK }: { topK: StreamingToken['topK'] }) {
  const maxProb = topK[0]?.prob || 1;
  return (
    <div className="flex gap-1 items-end" style={{ height: 32 }}>
      {topK.slice(0, 5).map((item, i) => {
        const height = (item.prob / maxProb) * 28 + 4;
        const barColor = i === 0 ? COLORS.cyan : i < 3 ? COLORS.accent : COLORS.textDim;
        return (
          <div key={i} className="flex flex-col items-center" style={{ width: 36 }}>
            <div
              className="rounded-t transition-all duration-300"
              style={{
                width: 12,
                height,
                background: barColor,
                opacity: 1 - i * 0.15,
              }}
            />
            <span className="font-mono truncate max-w-[36px]" style={{ fontSize: 7, color: barColor }}>
              {item.word === '\n' ? '\u21B5' : item.word}
            </span>
          </div>
        );
      })}
    </div>
  );
}

/** Attention inspection popup */
function AttentionInspector({
  data,
  tokenWord,
  onClose,
}: {
  data: ForwardPassAtResult;
  tokenWord: string;
  onClose: () => void;
}) {
  return (
    <div
      className="rounded-lg p-3 space-y-3"
      style={{
        background: COLORS.bgPanel,
        border: `1px solid ${COLORS.cyan}60`,
        boxShadow: `0 4px 20px ${COLORS.cyan}20`,
      }}
    >
      <div className="flex items-center justify-between">
        <span className="text-xs font-bold" style={{ color: COLORS.cyan }}>
          Attention per "{tokenWord}"
        </span>
        <button
          onClick={onClose}
          className="text-xs px-2 py-0.5 rounded"
          style={{ color: COLORS.textDim, background: COLORS.bg }}
        >
          Chiudi
        </button>
      </div>

      {/* Mini heatmaps per layer/head */}
      <div className="space-y-2 max-h-64 overflow-y-auto">
        {data.attentionWeights.map((layer, l) => (
          <div key={l}>
            <p className="text-[10px] font-bold mb-1" style={{ color: COLORS.textDim }}>Layer {l}</p>
            <div className="flex gap-2 flex-wrap">
              {layer.map((head, h) => (
                <div key={h}>
                  <p className="text-[9px] mb-0.5" style={{ color: COLORS.textDim }}>H{h}</p>
                  <MiniHeatmap weights={head} seqLen={data.seqLen} tokens={[]} />
                </div>
              ))}
            </div>
          </div>
        ))}
      </div>

      {/* Top probs at that position */}
      <div>
        <p className="text-[10px] font-bold mb-1" style={{ color: COLORS.textDim }}>
          Alternative probabili:
        </p>
        <div className="flex flex-wrap gap-1">
          {data.probs.slice(0, 5).map((p, i) => (
            <span
              key={i}
              className="font-mono text-[10px] px-1.5 py-0.5 rounded"
              style={{
                background: i === 0 ? COLORS.cyan + '30' : COLORS.bg,
                color: i === 0 ? COLORS.cyan : COLORS.textDim,
              }}
            >
              {p.token === '\n' ? '\\n' : p.token} {(p.prob * 100).toFixed(1)}%
            </span>
          ))}
        </div>
      </div>
    </div>
  );
}

export function PipelineView({
  forwardPassData, onRun, onGenerateStreaming,
  onForwardPassAt, onGenerateFromBranch,
  onAutocomplete, autocompleteSuggestions,
  streamingTokens, isGenerating,
  inspectedAttention, branchTokens, isBranching,
  generatedText, generatedProbs, generatedTokens, tokenizer,
  modelReady, nLayers, nHeads, sonification,
}: Props) {
  const [inputText, setInputText] = useState('il gatto dorme');
  const [currentStep, setCurrentStep] = useState(0);
  const [autoPlay, setAutoPlay] = useState(false);
  const autoPlayRef = useRef(false);
  const totalSteps = 5;
  const [temperature, setTemperature] = useState(0.3);
  const [showAutocomplete, setShowAutocomplete] = useState(false);
  const autocompleteTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  // F2: Inspection state
  const [inspectedIndex, setInspectedIndex] = useState<number | null>(null);
  const [inspectedWord, setInspectedWord] = useState('');
  const [branchPoint, setBranchPoint] = useState<number | null>(null);

  const handleRun = useCallback(() => {
    if (!inputText.trim()) return;
    onRun(inputText);
    onGenerateStreaming(inputText, 30, temperature, 5);
    setCurrentStep(1);
    setInspectedIndex(null);
    setBranchPoint(null);
  }, [inputText, onRun, onGenerateStreaming, temperature]);

  // Autocomplete: debounced forward pass on input change
  const handleInputChange = useCallback((text: string) => {
    setInputText(text);
    if (autocompleteTimerRef.current) clearTimeout(autocompleteTimerRef.current);
    if (modelReady && text.trim().length > 0) {
      autocompleteTimerRef.current = setTimeout(() => {
        onAutocomplete(text);
        setShowAutocomplete(true);
      }, 300);
    } else {
      setShowAutocomplete(false);
    }
  }, [modelReady, onAutocomplete]);

  // Play token tone when new streaming token arrives
  const prevTokenCountRef = useRef(0);
  useEffect(() => {
    if (streamingTokens.length > prevTokenCountRef.current) {
      const lastToken = streamingTokens[streamingTokens.length - 1];
      const prob = lastToken.topK[0]?.tokenId === lastToken.tokenId
        ? lastToken.topK[0].prob
        : (lastToken.topK.find(t => t.tokenId === lastToken.tokenId)?.prob ?? 0);
      sonification.playTokenTone(prob);
    }
    prevTokenCountRef.current = streamingTokens.length;
  }, [streamingTokens, sonification]);

  // When forward pass data arrives, advance to step 1 if not already
  useEffect(() => {
    if (forwardPassData && currentStep === 0) setCurrentStep(1);
  }, [forwardPassData, currentStep]);

  // Auto-play
  useEffect(() => {
    autoPlayRef.current = autoPlay;
  }, [autoPlay]);

  useEffect(() => {
    if (!autoPlay || !forwardPassData) return;
    const interval = setInterval(() => {
      if (!autoPlayRef.current) return;
      setCurrentStep(prev => {
        if (prev >= totalSteps) {
          setAutoPlay(false);
          return totalSteps;
        }
        return prev + 1;
      });
    }, 1500);
    return () => clearInterval(interval);
  }, [autoPlay, forwardPassData]);

  const data = forwardPassData;

  // F2: Handle click on a generated word to inspect attention
  const handleWordClick = useCallback((index: number, word: string) => {
    if (!streamingTokens.length) return;
    const token = streamingTokens[index];
    if (!token) return;

    setInspectedIndex(index);
    setInspectedWord(word);

    // Use the sequence up to that point
    const seqUpToHere = token.sequenceSoFar.slice(0, -1); // sequence before the sampled token
    const position = seqUpToHere.length - 1;
    if (position >= 0) {
      onForwardPassAt(seqUpToHere, position);
    }
  }, [streamingTokens, onForwardPassAt]);

  // F2: Handle click on an alternative token to branch
  const handleBranchClick = useCallback((altTokenId: number, atIndex: number) => {
    if (!streamingTokens.length) return;
    const token = streamingTokens[atIndex];
    if (!token) return;

    const seqUpToHere = token.sequenceSoFar.slice(0, -1);
    setBranchPoint(atIndex);
    onGenerateFromBranch(seqUpToHere, seqUpToHere.length - 1, altTokenId, 15, 0.3, 5);
  }, [streamingTokens, onGenerateFromBranch]);

  return (
    <div className="p-4 space-y-4 max-w-4xl mx-auto">
      {/* Input bar */}
      <div
        className="rounded-lg p-4"
        style={{ background: COLORS.bgCard, border: `1px solid ${COLORS.border}` }}
      >
        <label className="text-xs block mb-2 font-bold" style={{ color: COLORS.textDim }}>
          Scrivi una frase e osserva come il transformer la elabora, passo dopo passo
        </label>
        <div className="flex gap-2">
          <div className="flex-1 relative">
            <input
              type="text"
              value={inputText}
              onChange={e => handleInputChange(e.target.value)}
              onKeyDown={e => {
                if (e.key === 'Escape') { setShowAutocomplete(false); return; }
                if (e.key === 'Enter') { setShowAutocomplete(false); handleRun(); }
                if (e.key === 'Tab' && showAutocomplete && autocompleteSuggestions.length > 0) {
                  e.preventDefault();
                  setInputText(prev => prev + ' ' + autocompleteSuggestions[0].word);
                  setShowAutocomplete(false);
                }
              }}
              onBlur={() => { setTimeout(() => setShowAutocomplete(false), 150); }}
              className="w-full px-3 py-2 text-sm font-mono rounded"
              data-tutorial="pipeline-input"
              style={{
                background: COLORS.bg,
                color: COLORS.textBright,
                border: `1px solid ${COLORS.borderLight}`,
              }}
              placeholder="il gatto dorme sul divano..."
            />
            {/* Autocomplete suggestions */}
            {showAutocomplete && autocompleteSuggestions.length > 0 && inputText.trim().length > 0 && (
              <div
                className="absolute left-0 right-0 top-full mt-1 rounded overflow-hidden z-10"
                style={{ background: COLORS.bgPanel, border: `1px solid ${COLORS.borderLight}` }}
              >
                {autocompleteSuggestions.slice(0, 5).map((s, i) => (
                  <button
                    key={i}
                    onClick={() => { setInputText(prev => prev + ' ' + s.word); setShowAutocomplete(false); }}
                    className="w-full px-3 py-1 text-left text-xs font-mono flex justify-between items-center hover:opacity-80"
                    style={{
                      color: i === 0 ? COLORS.cyan : COLORS.textDim,
                      background: i === 0 ? COLORS.cyan + '10' : 'transparent',
                    }}
                  >
                    <span>{s.word === '\n' ? '\\n' : s.word}</span>
                    <span style={{ color: COLORS.textDim, fontSize: 10 }}>{(s.prob * 100).toFixed(1)}%</span>
                  </button>
                ))}
                <div className="px-3 py-0.5 text-[9px]" style={{ color: COLORS.textDim, borderTop: `1px solid ${COLORS.border}` }}>
                  Tab per accettare il primo suggerimento
                </div>
              </div>
            )}
          </div>
          <button
            onClick={handleRun}
            disabled={!modelReady || !inputText.trim()}
            className="px-4 py-2 text-xs font-bold rounded disabled:opacity-40"
            data-tutorial="analyze-btn"
            style={{ background: COLORS.cyan, color: '#000' }}
          >
            Analizza
          </button>
        </div>
        {data && (
          <div className="flex items-center gap-3 mt-3">
            <div className="flex gap-1">
              {Array.from({ length: totalSteps }, (_, i) => (
                <button
                  key={i}
                  onClick={() => { setAutoPlay(false); setCurrentStep(i + 1); }}
                  className="w-7 h-7 rounded text-xs font-bold"
                  style={{
                    background: currentStep >= i + 1 ? COLORS.cyan : COLORS.border,
                    color: currentStep >= i + 1 ? '#000' : COLORS.textDim,
                    transition: 'all 0.3s',
                  }}
                >
                  {i + 1}
                </button>
              ))}
            </div>
            <button
              onClick={() => { setCurrentStep(1); setAutoPlay(true); }}
              className="px-3 py-1.5 text-xs rounded"
              style={{
                background: autoPlay ? COLORS.green : COLORS.bgPanel,
                color: autoPlay ? '#000' : COLORS.textDim,
                border: `1px solid ${COLORS.border}`,
              }}
            >
              {autoPlay ? 'In riproduzione...' : 'Auto-play'}
            </button>
            <span className="text-xs font-mono" style={{ color: COLORS.textDim }}>
              Step {currentStep} / {totalSteps}
            </span>
          </div>
        )}
      </div>

      {!data && modelReady && (
        <div className="text-center py-12" style={{ color: COLORS.textDim }}>
          <p className="text-sm">Scrivi una frase e premi "Analizza" per vedere il processo completo</p>
        </div>
      )}

      {!modelReady && (
        <div className="text-center py-12" style={{ color: COLORS.textDim }}>
          <p className="text-sm">Inizializza e addestra il modello per usare questa vista</p>
        </div>
      )}

      {data && (
        <div className="space-y-3">
          {/* Step 1: Tokenization */}
          <StepCard
            step={1}
            title="Tokenizzazione"
            description="Il testo viene spezzato in token (parole). Ogni parola diventa un numero intero."
            active={currentStep >= 1}
          >
            <div className="flex flex-wrap gap-1.5">
              {data.tokens.map((tok, i) => {
                const display = tok.token === '\n' ? '\u21B5' : tok.token;
                return (
                  <div key={i} className="text-center">
                    <div
                      className="px-2 py-1 rounded text-sm font-mono font-bold"
                      style={{ color: tokenColor(tok.token), background: COLORS.bg }}
                    >
                      {display}
                    </div>
                    <div className="text-[9px] font-mono mt-0.5" style={{ color: COLORS.textDim }}>
                      {tok.id}
                    </div>
                    {currentStep >= 1 && (
                      <div
                        className="h-4 flex items-end justify-center"
                        style={{ opacity: currentStep >= 2 ? 1 : 0, transition: 'opacity 0.5s' }}
                      >
                        <span style={{ color: COLORS.textDim, fontSize: 10 }}>↓</span>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </StepCard>

          {/* Step 2: Embedding */}
          <StepCard
            step={2}
            title="Embedding"
            description={`Ogni token ID viene convertito in un vettore a ${data.embeddings[0]?.length ?? 0}+ dimensioni (qui mostriamo le prime 8). Si aggiunge anche l'encoding posizionale.`}
            active={currentStep >= 2}
          >
            <div className="overflow-x-auto">
              <table className="text-[10px] font-mono" style={{ borderCollapse: 'separate', borderSpacing: 2 }}>
                <thead>
                  <tr>
                    <th className="px-1 text-right" style={{ color: COLORS.textDim }}>tok</th>
                    {data.embeddings[0]?.map((_, d) => (
                      <th key={d} className="px-1 text-center" style={{ color: COLORS.textDim }}>
                        d{d}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {data.tokens.map((tok, i) => (
                    <tr key={i}>
                      <td className="px-1 text-right font-bold" style={{ color: tokenColor(tok.token) }}>
                        {tok.token === '\n' ? '\u21B5' : tok.token}
                      </td>
                      {data.embeddings[i]?.map((val, d) => {
                        const abs = Math.abs(val);
                        const maxAbs = 2;
                        const intensity = Math.min(1, abs / maxAbs);
                        const bg = val > 0
                          ? `rgba(64, 200, 224, ${intensity * 0.4})`
                          : `rgba(224, 88, 88, ${intensity * 0.4})`;
                        return (
                          <td
                            key={d}
                            className="px-1.5 py-0.5 text-center rounded"
                            style={{ background: bg, color: COLORS.textBright }}
                          >
                            {val.toFixed(2)}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="mt-2 text-[10px]" style={{ color: COLORS.textDim }}>
              Blu = positivo, Rosso = negativo. Queste sono le prime 8 delle {data.embeddings[0]?.length ?? '?'}+ dimensioni del vettore.
            </p>
          </StepCard>

          {/* Step 3: Attention */}
          <StepCard
            step={3}
            title="Self-Attention"
            description={`Ogni token "guarda" i token precedenti per capire il contesto. La maschera causale impedisce di guardare il futuro.`}
            active={currentStep >= 3}
          >
            <div className="space-y-3">
              {data.attentionWeights.map((layer, l) => (
                <div key={l}>
                  <p className="text-xs font-bold mb-2" style={{ color: COLORS.textDim }}>
                    Layer {l}
                  </p>
                  <div className="flex gap-4 flex-wrap">
                    {layer.map((head, h) => (
                      <div key={h}>
                        <p className="text-[10px] mb-1" style={{ color: COLORS.textDim }}>Head {h}</p>
                        <MiniHeatmap
                          weights={head}
                          seqLen={data.seqLen}
                          tokens={data.tokens}
                        />
                      </div>
                    ))}
                  </div>
                </div>
              ))}
              <p className="text-[10px]" style={{ color: COLORS.textDim }}>
                Ogni cella mostra quanto un token (riga) presta attenzione a un altro token (colonna).
                Pi&ugrave; chiaro = pi&ugrave; attenzione. Il triangolo scuro in alto a destra &egrave; la maschera causale.
              </p>
            </div>
          </StepCard>

          {/* Step 4: Output Probabilities */}
          <StepCard
            step={4}
            title="Predizione del prossimo token"
            description="Dopo aver attraversato tutti i layer, il modello produce una distribuzione di probabilità sulla prossima parola."
            active={currentStep >= 4}
          >
            <div className="space-y-1.5">
              <p className="text-xs mb-2" style={{ color: COLORS.textDim }}>
                Dato "<span style={{ color: COLORS.textBright }}>{inputText}</span>", il modello predice:
              </p>
              {data.outputProbs.map((item, i) => {
                const maxProb = data.outputProbs[0]?.prob || 1;
                const width = (item.prob / maxProb) * 100;
                const displayToken = item.token === '\n' ? '\\n' : item.token;
                const barColor = i === 0 ? COLORS.cyan
                  : i < 3 ? COLORS.accent
                  : COLORS.accentBright + '60';
                return (
                  <div key={i} className="flex items-center gap-2">
                    <span className="font-mono text-xs w-16 text-right shrink-0 truncate" style={{ color: COLORS.textBright }}>
                      {displayToken}
                    </span>
                    <div className="flex-1 h-4 rounded overflow-hidden" style={{ background: COLORS.bg }}>
                      <div
                        className="h-full rounded transition-all duration-500"
                        style={{
                          width: `${width}%`,
                          background: barColor,
                          boxShadow: i === 0 ? `0 0 8px ${COLORS.cyan}60` : 'none',
                        }}
                      />
                    </div>
                    <span className="font-mono text-xs w-12 text-right shrink-0" style={{ color: COLORS.textDim }}>
                      {(item.prob * 100).toFixed(1)}%
                    </span>
                  </div>
                );
              })}
              <div
                className="mt-3 p-3 rounded text-center"
                style={{ background: COLORS.bg, border: `1px solid ${COLORS.borderLight}` }}
              >
                <span className="text-xs" style={{ color: COLORS.textDim }}>Prossima parola pi&ugrave; probabile: </span>
                <span
                  className="text-lg font-mono font-bold"
                  style={{ color: COLORS.cyan, textShadow: `0 0 10px ${COLORS.cyan}80` }}
                >
                  {data.outputProbs[0]?.token === '\n' ? '\\n' : data.outputProbs[0]?.token}
                </span>
                <span className="text-xs ml-2" style={{ color: COLORS.textDim }}>
                  ({(data.outputProbs[0]?.prob * 100).toFixed(1)}%)
                </span>
              </div>
            </div>
          </StepCard>

          {/* Step 5: Generation — Streaming Typewriter (F1) + Interactive (F2) */}
          <StepCard
            step={5}
            title="Generazione autoregressiva"
            description="Il processo dello Step 4 viene ripetuto: ad ogni passo si sceglie una parola dalla distribuzione, la si aggiunge alla sequenza, e si ripete. Clicca su una parola per esplorare le alternative."
            active={currentStep >= 5}
          >
            <div className="space-y-3">
              {/* Temperature slider */}
              <div className="flex items-center gap-3">
                <label className="text-[10px] shrink-0" style={{ color: COLORS.textDim }}>
                  Temperatura:
                </label>
                <input
                  type="range"
                  min={0.1}
                  max={2}
                  step={0.1}
                  value={temperature}
                  onChange={e => setTemperature(Number(e.target.value))}
                  className="flex-1 h-1 rounded appearance-none"
                  style={{ accentColor: COLORS.cyan }}
                />
                <span className="text-[10px] font-mono w-8 text-right" style={{ color: COLORS.cyan }}>
                  {temperature.toFixed(1)}
                </span>
                <button
                  onClick={() => {
                    onGenerateStreaming(inputText, 30, temperature, 5);
                  }}
                  disabled={!modelReady || isGenerating}
                  className="text-[10px] px-2 py-0.5 rounded disabled:opacity-40"
                  style={{ color: COLORS.textDim, border: `1px solid ${COLORS.border}` }}
                >
                  Rigenera
                </button>
              </div>
              {/* Main generation with typewriter effect */}
              <div
                className="p-3 rounded font-mono text-sm leading-relaxed"
                style={{ background: COLORS.bg, border: `1px solid ${COLORS.borderLight}` }}
              >
                <span style={{ color: COLORS.textDim }}>{inputText} </span>
                {streamingTokens.map((st, i) => {
                  const prob = st.topK[0]?.tokenId === st.tokenId ? st.topK[0].prob : (st.topK.find(t => t.tokenId === st.tokenId)?.prob ?? 0);
                  const color = confidenceColor(prob);
                  return (
                    <span
                      key={i}
                      className="streaming-token cursor-pointer hover:underline"
                      style={{
                        color,
                        textShadow: prob > 0.8 ? `0 0 6px ${color}80` : 'none',
                        animationDelay: `${i * 0.05}s`,
                      }}
                      title={`Clicca per esplorare — "${st.tokenWord}" p=${(prob * 100).toFixed(1)}%`}
                      onClick={() => handleWordClick(i, st.tokenWord)}
                    >
                      {st.tokenWord === '\n' ? '\u21B5\n' : ' ' + st.tokenWord}
                    </span>
                  );
                })}
                {isGenerating && <span className="blinking-cursor">▌</span>}
              </div>

              {/* Mini prob bar for the last token */}
              {streamingTokens.length > 0 && (
                <div className="flex items-center gap-3">
                  <span className="text-[10px] shrink-0" style={{ color: COLORS.textDim }}>
                    Ultimo token:
                  </span>
                  <MiniProbBar topK={streamingTokens[streamingTokens.length - 1].topK} />
                </div>
              )}

              {/* Top-K alternatives strip */}
              {streamingTokens.length > 0 && (
                <div className="overflow-x-auto">
                  <div className="flex gap-px">
                    {streamingTokens.slice(0, 20).map((st, i) => (
                      <div
                        key={i}
                        className="flex flex-col items-center rounded px-1 py-0.5"
                        style={{
                          background: inspectedIndex === i ? COLORS.cyan + '20' : COLORS.bg,
                          border: inspectedIndex === i ? `1px solid ${COLORS.cyan}40` : '1px solid transparent',
                          minWidth: '40px',
                          fontSize: '8px',
                          cursor: 'pointer',
                        }}
                        onClick={() => handleWordClick(i, st.tokenWord)}
                      >
                        {st.topK.slice(0, 3).map((alt, j) => (
                          <span
                            key={j}
                            className="font-mono truncate max-w-[60px]"
                            style={{
                              color: alt.tokenId === st.tokenId ? COLORS.textBright : COLORS.textDim,
                              opacity: 1 - j * 0.3,
                              cursor: j > 0 ? 'pointer' : 'default',
                            }}
                            onClick={(e) => {
                              if (j > 0) {
                                e.stopPropagation();
                                handleBranchClick(alt.tokenId, i);
                              }
                            }}
                            title={j > 0 ? `Branch: usa "${alt.word}" al posto di "${st.tokenWord}"` : undefined}
                          >
                            {alt.word === '\n' ? '\u21B5' : alt.word}
                          </span>
                        ))}
                      </div>
                    ))}
                  </div>
                  <p className="mt-1 text-[10px]" style={{ color: COLORS.textDim }}>
                    Top-3 alternative per posizione — clicca un'alternativa per esplorare un branch
                  </p>
                </div>
              )}

              {/* F2: Attention inspector popup */}
              {inspectedAttention && inspectedIndex !== null && (
                <AttentionInspector
                  data={inspectedAttention}
                  tokenWord={inspectedWord}
                  onClose={() => { setInspectedIndex(null); }}
                />
              )}

              {/* F2: Branch display */}
              {branchTokens.length > 0 && branchPoint !== null && (
                <div
                  className="p-3 rounded font-mono text-sm leading-relaxed"
                  style={{
                    background: COLORS.bg,
                    border: `1px solid ${COLORS.purple}40`,
                    borderLeft: `3px solid ${COLORS.purple}`,
                  }}
                >
                  <span className="text-[10px] block mb-1" style={{ color: COLORS.purple }}>
                    Branch alternativo (posizione {branchPoint}):
                  </span>
                  <span style={{ color: COLORS.textDim }}>
                    {inputText}{' '}
                    {streamingTokens.slice(0, branchPoint).map(t => t.tokenWord).join(' ')}{' '}
                  </span>
                  {branchTokens.map((bt, i) => (
                    <span
                      key={i}
                      className="streaming-token"
                      style={{
                        color: COLORS.purple,
                        animationDelay: `${i * 0.05}s`,
                      }}
                    >
                      {bt.tokenWord === '\n' ? '\u21B5\n' : ' ' + bt.tokenWord}
                    </span>
                  ))}
                  {isBranching && <span className="blinking-cursor" style={{ color: COLORS.purple }}>▌</span>}
                </div>
              )}

              {/* Legend */}
              <div className="flex gap-3 text-[10px]" style={{ color: COLORS.textDim }}>
                <span><span style={{ color: COLORS.green }}>■</span> Alta confidenza (&gt;80%)</span>
                <span><span style={{ color: COLORS.yellow }}>■</span> Media (60-80%)</span>
                <span><span style={{ color: COLORS.orange }}>■</span> Bassa (30-60%)</span>
                <span><span style={{ color: COLORS.red }}>■</span> Molto bassa (&lt;30%)</span>
              </div>

              {streamingTokens.length === 0 && !isGenerating && (
                <p className="text-xs" style={{ color: COLORS.textDim }}>
                  Premi "Analizza" per generare testo
                </p>
              )}
            </div>
          </StepCard>
        </div>
      )}
    </div>
  );
}
