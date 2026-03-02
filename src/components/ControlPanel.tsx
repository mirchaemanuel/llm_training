import { useState, useCallback, useMemo } from 'react';
import { COLORS } from '../utils/colors';
import { LossChart } from './LossChart';
import { DEFAULT_CORPUS } from '../data/corpus';
import type { TrainingConfig } from '../worker/training.worker';
import type { TrainingMetrics, ModelInfo, TrainingStatus } from '../hooks/useTraining';
import type { Sonification } from '../hooks/useSonification';

interface Props {
  status: TrainingStatus;
  metrics: TrainingMetrics | null;
  lossHistory: number[];
  modelInfo: ModelInfo | null;
  error: string | null;
  autoStopReason: string | null;
  onInit: (config: TrainingConfig, corpus: string) => void;
  onStart: () => void;
  onStop: () => void;
  onReset: () => void;
  onGenerate: (seed: string, maxLen: number, temperature: number, topK: number) => void;
  onGetProbs: (seed: string) => void;
  onExportWeights: () => void;
  onImportWeights: () => void;
  sonification: Sonification;
}

function NumberInput({
  label, value, onChange, min, max, step = 1, hint,
}: {
  label: string; value: number; onChange: (v: number) => void;
  min: number; max: number; step?: number; hint?: string;
}) {
  return (
    <div className="flex items-center justify-between gap-2">
      <label className="text-xs shrink-0" style={{ color: COLORS.textDim }} title={hint}>{label}</label>
      <input
        type="number"
        value={value}
        onChange={e => onChange(Number(e.target.value))}
        min={min}
        max={max}
        step={step}
        className="w-20 px-2 py-1 text-xs font-mono rounded text-right"
        style={{
          background: COLORS.bgCard,
          color: COLORS.textBright,
          border: `1px solid ${COLORS.border}`,
        }}
      />
    </div>
  );
}

// ─── Preset definitions ───

interface Preset {
  label: string;
  description: string;
  dModel: number;
  nLayers: number;
  nHeads: number;
  dFF: number;
  contextLength: number;
  learningRate: number;
  totalSteps: number;
}

const PRESETS: Preset[] = [
  {
    label: 'Piccolo',
    description: '~20K params, 3-10s',
    dModel: 32, nLayers: 2, nHeads: 2, dFF: 64,
    contextLength: 64, learningRate: 0.001, totalSteps: 3000,
  },
  {
    label: 'Medio',
    description: '~150K params, 15-40s',
    dModel: 64, nLayers: 3, nHeads: 4, dFF: 256,
    contextLength: 64, learningRate: 0.001, totalSteps: 4000,
  },
  {
    label: 'Grande',
    description: '~500K params, 30-90s',
    dModel: 128, nLayers: 4, nHeads: 4, dFF: 512,
    contextLength: 64, learningRate: 0.0008, totalSteps: 5000,
  },
];

export function ControlPanel({
  status, metrics, lossHistory, modelInfo, error, autoStopReason,
  onInit, onStart, onStop, onReset, onGenerate, onGetProbs,
  onExportWeights, onImportWeights, sonification,
}: Props) {
  const [dModel, setDModel] = useState(32);
  const [nLayers, setNLayers] = useState(2);
  const [nHeads, setNHeads] = useState(2);
  const [dFF, setDFF] = useState(64);
  const [contextLength, setContextLength] = useState(64);
  const [learningRate, setLearningRate] = useState(0.001);
  const [batchSize] = useState(1);
  const [totalSteps, setTotalSteps] = useState(3000);

  const [seedText, setSeedText] = useState('il gatto');
  const [temperature, setTemperature] = useState(0.8);
  const [genLen, setGenLen] = useState(60);

  // Corpus editing
  const [corpus, setCorpus] = useState(DEFAULT_CORPUS);
  const [showCorpus, setShowCorpus] = useState(false);
  const [showParams, setShowParams] = useState(false);

  const isTraining = status === 'training';
  const canTrain = status === 'initialized' || status === 'stopped' || status === 'converged';

  // Corpus stats
  const corpusStats = useMemo(() => {
    const words = corpus.match(/\S+|\n/g) || [];
    const unique = new Set(words);
    const lines = corpus.trim().split('\n').filter(l => l.trim()).length;
    return { words: words.length, unique: unique.size, lines };
  }, [corpus]);

  // Estimated param count
  const estimatedParams = useMemo(() => {
    const vocabEstimate = corpusStats.unique;
    const emb = vocabEstimate * dModel + contextLength * dModel;
    const attn = dModel * dModel * 3 + dModel * 3 + dModel * dModel + dModel;
    const ffn = dModel * dFF + dFF + dFF * dModel + dModel;
    const ln = dModel * 4;
    return emb + nLayers * (attn + ffn + ln) + dModel * 2;
  }, [dModel, nLayers, dFF, contextLength, corpusStats.unique]);

  const applyPreset = useCallback((p: Preset) => {
    setDModel(p.dModel);
    setNLayers(p.nLayers);
    setNHeads(p.nHeads);
    setDFF(p.dFF);
    setContextLength(p.contextLength);
    setLearningRate(p.learningRate);
    setTotalSteps(p.totalSteps);
  }, []);

  const handleInit = useCallback(() => {
    onInit({
      dModel, nLayers, nHeads, dFF, contextLength,
      learningRate, batchSize, totalSteps,
      warmupSteps: Math.floor(totalSteps * 0.1),
    }, corpus);
  }, [dModel, nLayers, nHeads, dFF, contextLength, learningRate, batchSize, totalSteps, corpus, onInit]);

  const handleGenerate = useCallback(() => {
    onGenerate(seedText, genLen, temperature, 10);
  }, [seedText, genLen, temperature, onGenerate]);

  const formatTime = (secs: number) => {
    const m = Math.floor(secs / 60);
    const s = Math.floor(secs % 60);
    return `${m}:${s.toString().padStart(2, '0')}`;
  };

  return (
    <div
      className="h-full overflow-y-auto"
      style={{
        background: COLORS.bgPanel,
        borderRight: `1px solid ${COLORS.border}`,
        scrollbarWidth: 'thin',
      }}
    >
      {/* Header */}
      <div className="p-3 border-b" style={{ borderColor: COLORS.border }}>
        <h1
          className="text-sm font-bold tracking-wider"
          style={{ color: COLORS.cyan }}
        >
          &#956;TRANSFORMER
        </h1>
        <p className="text-xs mt-0.5" style={{ color: COLORS.textDim }}>
          Interactive Mini LLM Visualizer
        </p>
      </div>

      {/* Presets */}
      <div className="p-3 border-b space-y-2" style={{ borderColor: COLORS.border }}>
        <h2 className="text-xs font-bold uppercase tracking-wider" style={{ color: COLORS.textDim }}>
          Preset modello
        </h2>
        <div className="grid grid-cols-3 gap-1">
          {PRESETS.map((p) => {
            const isActive = p.dModel === dModel && p.nLayers === nLayers && p.nHeads === nHeads && p.dFF === dFF;
            return (
              <button
                key={p.label}
                onClick={() => applyPreset(p)}
                disabled={isTraining}
                className="px-1.5 py-2 text-center rounded disabled:opacity-40 transition-all"
                style={{
                  background: isActive ? COLORS.cyan + '20' : COLORS.bgCard,
                  border: `1px solid ${isActive ? COLORS.cyan : COLORS.border}`,
                  color: isActive ? COLORS.cyan : COLORS.textDim,
                }}
              >
                <div className="text-[11px] font-bold">{p.label}</div>
                <div className="text-[9px] mt-0.5">{p.description}</div>
              </button>
            );
          })}
        </div>
      </div>

      {/* Hyperparameters (collapsible) */}
      <div className="border-b" style={{ borderColor: COLORS.border }}>
        <button
          onClick={() => setShowParams(!showParams)}
          className="w-full p-3 flex items-center justify-between text-xs font-bold uppercase tracking-wider"
          style={{ color: COLORS.textDim }}
        >
          <span>Parametri avanzati</span>
          <span style={{ color: COLORS.accent }}>{showParams ? '−' : '+'}</span>
        </button>
        {showParams && (
          <div className="px-3 pb-3 space-y-2">
            <NumberInput label="d_model" value={dModel} onChange={setDModel} min={8} max={256} step={8}
              hint="Dimensione vettori embedding" />
            <NumberInput label="n_layers" value={nLayers} onChange={setNLayers} min={1} max={8}
              hint="Numero di layer del transformer" />
            <NumberInput label="n_heads" value={nHeads} onChange={setNHeads} min={1} max={8}
              hint="Teste di attenzione per layer" />
            <NumberInput label="d_ff" value={dFF} onChange={setDFF} min={16} max={1024} step={16}
              hint="Dimensione feed-forward network" />
            <NumberInput label="ctx_len" value={contextLength} onChange={setContextLength} min={16} max={128} step={16}
              hint="Lunghezza massima sequenza" />
            <NumberInput label="lr" value={learningRate} onChange={setLearningRate} min={0.0001} max={0.01} step={0.0001}
              hint="Learning rate" />
            <NumberInput label="steps" value={totalSteps} onChange={setTotalSteps} min={100} max={20000} step={100}
              hint="Numero massimo di step di training" />
          </div>
        )}
        <div className="px-3 pb-3">
          <div
            className="text-xs p-2 rounded font-mono"
            style={{ background: COLORS.bgCard, color: COLORS.textDim }}
          >
            <div>params stimati: <span style={{ color: COLORS.textBright }}>{estimatedParams.toLocaleString()}</span></div>
            {modelInfo && (
              <div className="mt-1 space-y-0.5 text-[10px]">
                <div>emb: {modelInfo.paramsBreakdown.embedding.toLocaleString()}</div>
                <div>attn/layer: {modelInfo.paramsBreakdown.attentionPerLayer.toLocaleString()}</div>
                <div>ffn/layer: {modelInfo.paramsBreakdown.ffnPerLayer.toLocaleString()}</div>
                <div>total: <span style={{ color: COLORS.accent }}>{modelInfo.paramsBreakdown.total.toLocaleString()}</span></div>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Corpus (collapsible) */}
      <div className="border-b" style={{ borderColor: COLORS.border }}>
        <button
          onClick={() => setShowCorpus(!showCorpus)}
          className="w-full p-3 flex items-center justify-between text-xs font-bold uppercase tracking-wider"
          style={{ color: COLORS.textDim }}
        >
          <span>Corpus di training</span>
          <span className="flex items-center gap-2">
            <span className="text-[10px] font-normal normal-case"
              style={{ color: COLORS.textDim }}>
              {corpusStats.lines} frasi, {corpusStats.unique} parole
            </span>
            <span style={{ color: COLORS.accent }}>{showCorpus ? '−' : '+'}</span>
          </span>
        </button>
        {showCorpus && (
          <div className="px-3 pb-3 space-y-2">
            <textarea
              value={corpus}
              onChange={e => setCorpus(e.target.value)}
              disabled={isTraining}
              className="w-full h-48 px-2 py-2 text-[11px] font-mono rounded resize-y leading-relaxed disabled:opacity-50"
              style={{
                background: COLORS.bg,
                color: COLORS.textBright,
                border: `1px solid ${COLORS.borderLight}`,
              }}
              placeholder="Scrivi le frasi di training, una per riga..."
            />
            <div className="flex items-center justify-between">
              <span className="text-[10px]" style={{ color: COLORS.textDim }}>
                Una frase per riga. Il modello impara a predire la parola successiva.
              </span>
              <button
                onClick={() => setCorpus(DEFAULT_CORPUS)}
                className="text-[10px] px-2 py-0.5 rounded shrink-0"
                style={{ color: COLORS.textDim, border: `1px solid ${COLORS.border}` }}
              >
                Ripristina default
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Controls */}
      <div className="p-3 border-b space-y-2" style={{ borderColor: COLORS.border }}>
        <h2 className="text-xs font-bold uppercase tracking-wider" style={{ color: COLORS.textDim }}>
          Training
        </h2>
        <div className="grid grid-cols-2 gap-1.5">
          <button
            onClick={handleInit}
            disabled={isTraining}
            className="px-2 py-1.5 text-xs rounded font-bold disabled:opacity-40"
            data-tutorial="init-btn"
            style={{
              background: COLORS.accent,
              color: '#fff',
            }}
          >
            Initialize
          </button>
          {isTraining ? (
            <button
              onClick={onStop}
              className="px-2 py-1.5 text-xs rounded font-bold"
              style={{ background: COLORS.red, color: '#fff' }}
            >
              Stop
            </button>
          ) : (
            <button
              onClick={onStart}
              disabled={!canTrain}
              className="px-2 py-1.5 text-xs rounded font-bold disabled:opacity-40"
              data-tutorial="train-btn"
              style={{ background: COLORS.green, color: '#000' }}
            >
              Train
            </button>
          )}
          <button
            onClick={onReset}
            disabled={isTraining}
            className="col-span-2 px-2 py-1 text-xs rounded disabled:opacity-40"
            style={{
              background: 'transparent',
              color: COLORS.textDim,
              border: `1px solid ${COLORS.border}`,
            }}
          >
            Reset
          </button>
        </div>
        {/* Save/Load/Sound */}
        <div className="flex gap-1.5">
          <button
            onClick={onExportWeights}
            disabled={!canTrain}
            className="flex-1 px-2 py-1 text-[10px] rounded disabled:opacity-40"
            style={{ color: COLORS.textDim, border: `1px solid ${COLORS.border}` }}
          >
            Salva
          </button>
          <button
            onClick={onImportWeights}
            disabled={isTraining}
            className="flex-1 px-2 py-1 text-[10px] rounded disabled:opacity-40"
            style={{ color: COLORS.textDim, border: `1px solid ${COLORS.border}` }}
          >
            Carica
          </button>
          <button
            onClick={sonification.toggle}
            className="flex-1 px-2 py-1 text-[10px] rounded"
            style={{
              color: sonification.enabled ? COLORS.cyan : COLORS.textDim,
              border: `1px solid ${sonification.enabled ? COLORS.cyan + '60' : COLORS.border}`,
              background: sonification.enabled ? COLORS.cyan + '15' : 'transparent',
            }}
          >
            {sonification.enabled ? 'Suono ON' : 'Suono OFF'}
          </button>
        </div>

        {error && (
          <div className="text-xs p-2 rounded" style={{ background: COLORS.redDim, color: COLORS.red }}>
            {error}
          </div>
        )}
        {autoStopReason && (
          <div className="text-xs p-2 rounded" style={{ background: COLORS.greenDim, color: COLORS.green }}>
            {autoStopReason}
          </div>
        )}
      </div>

      {/* Metrics */}
      <div className="p-3 border-b space-y-2" style={{ borderColor: COLORS.border }}>
        <h2 className="text-xs font-bold uppercase tracking-wider" style={{ color: COLORS.textDim }}>
          Metrics
        </h2>
        {metrics ? (
          <div className="space-y-1 text-xs font-mono">
            <div className="flex justify-between">
              <span style={{ color: COLORS.textDim }}>step</span>
              <span style={{ color: COLORS.textBright }}>{metrics.step}</span>
            </div>
            <div className="flex justify-between">
              <span style={{ color: COLORS.textDim }}>loss</span>
              <span style={{ color: metrics.loss < 2 ? COLORS.green : COLORS.textBright }}>
                {metrics.loss.toFixed(4)}
              </span>
            </div>
            <div className="flex justify-between">
              <span style={{ color: COLORS.textDim }}>lr</span>
              <span style={{ color: COLORS.textBright }}>{metrics.lr.toExponential(2)}</span>
            </div>
            <div className="flex justify-between">
              <span style={{ color: COLORS.textDim }}>tok/s</span>
              <span style={{ color: COLORS.textBright }}>{Math.round(metrics.tokensPerSec)}</span>
            </div>
            <div className="flex justify-between">
              <span style={{ color: COLORS.textDim }}>time</span>
              <span style={{ color: COLORS.textBright }}>{formatTime(metrics.elapsed)}</span>
            </div>
          </div>
        ) : (
          <p className="text-xs" style={{ color: COLORS.textDim }}>No data yet</p>
        )}
        <LossChart data={lossHistory} />
      </div>

      {/* Generation */}
      <div className="p-3 space-y-2">
        <h2 className="text-xs font-bold uppercase tracking-wider" style={{ color: COLORS.textDim }}>
          Generation
        </h2>
        <div>
          <label className="text-xs block mb-1" style={{ color: COLORS.textDim }}>Seed text</label>
          <input
            type="text"
            value={seedText}
            onChange={e => setSeedText(e.target.value)}
            className="w-full px-2 py-1.5 text-xs font-mono rounded"
            style={{
              background: COLORS.bgCard,
              color: COLORS.textBright,
              border: `1px solid ${COLORS.border}`,
            }}
            placeholder="il gatto"
          />
        </div>
        <div className="flex gap-2">
          <NumberInput label="temp" value={temperature} onChange={setTemperature} min={0.1} max={2} step={0.1} />
          <NumberInput label="len" value={genLen} onChange={setGenLen} min={10} max={200} step={10} />
        </div>
        <div className="grid grid-cols-2 gap-1.5">
          <button
            onClick={handleGenerate}
            disabled={!canTrain && !isTraining}
            className="px-2 py-1.5 text-xs rounded font-bold disabled:opacity-40"
            style={{ background: COLORS.purple, color: '#fff' }}
          >
            Generate
          </button>
          <button
            onClick={() => onGetProbs(seedText)}
            disabled={!canTrain && !isTraining}
            className="px-2 py-1.5 text-xs rounded font-bold disabled:opacity-40"
            style={{ background: COLORS.cyan, color: '#000' }}
          >
            Get Probs
          </button>
        </div>
      </div>

      {/* Status indicator */}
      <div className="p-3 border-t" style={{ borderColor: COLORS.border }}>
        <div className="flex items-center gap-2">
          <div
            className="w-2 h-2 rounded-full"
            style={{
              background:
                isTraining ? COLORS.green
                : status === 'converged' ? COLORS.cyan
                : status === 'initialized' ? COLORS.accent
                : COLORS.textDim,
              boxShadow: isTraining ? `0 0 6px ${COLORS.green}` : 'none',
            }}
          />
          <span className="text-xs font-mono" style={{ color: COLORS.textDim }}>
            {status.toUpperCase()}
          </span>
        </div>
      </div>
    </div>
  );
}
