import { useState, useCallback, useEffect, useRef } from 'react';
import { useTraining } from './hooks/useTraining';
import { useTutorial } from './hooks/useTutorial';
import { useSonification } from './hooks/useSonification';
import { ControlPanel } from './components/ControlPanel';
import { TokenDisplay } from './components/TokenDisplay';
import { EmbeddingViz } from './components/EmbeddingViz';
import { TrainingParticles } from './components/TrainingParticles';
import { AttentionHeatmap } from './components/AttentionHeatmap';
import { AttentionArcs } from './components/AttentionArcs';
import { TransformerFlow } from './components/TransformerFlow';
import { ProbabilityBars } from './components/ProbabilityBars';
import { GenerationView } from './components/GenerationView';
import { PipelineView } from './components/PipelineView';
import { TutorialOverlay } from './components/TutorialOverlay';
import { PerplexityMeter } from './components/PerplexityMeter';
import { GradientHeatmap } from './components/GradientHeatmap';
import { COLORS } from './utils/colors';
import { DEFAULT_CORPUS } from './data/corpus';
import type { TutorialStep } from './data/tutorial';

type Tab = 'pipeline' | 'tokens' | 'embedding' | 'attention' | 'flow' | 'probs' | 'generation' | 'perplexity' | 'gradients';

const TABS: { id: Tab; label: string; icon: string }[] = [
  { id: 'pipeline', label: 'Pipeline Interattiva', icon: '🔬' },
  { id: 'tokens', label: 'Tokenization', icon: '🔤' },
  { id: 'embedding', label: 'Embedding Space', icon: '🌐' },
  { id: 'attention', label: 'Attention', icon: '🧠' },
  { id: 'flow', label: 'Transformer Flow', icon: '⚡' },
  { id: 'probs', label: 'Probabilities', icon: '📊' },
  { id: 'generation', label: 'Generation', icon: '📝' },
  { id: 'perplexity', label: 'Perplexity', icon: '🎯' },
  { id: 'gradients', label: 'Gradients', icon: '🔥' },
];

interface VisConfig {
  dModel: number;
  nLayers: number;
  nHeads: number;
  dFF: number;
}

function App() {
  const training = useTraining();
  const tutorial = useTutorial();
  const sonification = useSonification();
  const [activeTab, setActiveTab] = useState<Tab>('pipeline');
  const [visConfig, setVisConfig] = useState<VisConfig>({
    dModel: 32, nLayers: 2, nHeads: 2, dFF: 64,
  });

  const sampleText = 'il gatto dorme sul divano e sogna';

  const handleInit: typeof training.init = (config, corpus) => {
    setVisConfig({
      dModel: config.dModel,
      nLayers: config.nLayers,
      nHeads: config.nHeads,
      dFF: config.dFF,
    });
    training.init(config, corpus);
  };

  // Sonification: play loss tone on each training step
  const prevStepRef = useRef(0);
  useEffect(() => {
    if (!training.metrics) return;
    if (training.metrics.step !== prevStepRef.current && training.metrics.step % 10 === 0) {
      sonification.playLossTone(training.metrics.loss);
      prevStepRef.current = training.metrics.step;
    }
  }, [training.metrics, sonification]);

  // Quando parte il training, mostra subito lo spazio degli embedding:
  // i token "prendono vita" muovendosi in 3D mentre il modello impara.
  const prevStatusRef = useRef(training.status);
  useEffect(() => {
    if (training.status === 'training' && prevStatusRef.current !== 'training') {
      setActiveTab('embedding');
    }
    prevStatusRef.current = training.status;
  }, [training.status]);

  // Save/Load handlers
  const handleExportWeights = useCallback(() => {
    training.exportWeights();
  }, [training]);

  // Download exported weights when ready
  useEffect(() => {
    if (!training.exportedWeights) return;
    const json = JSON.stringify(training.exportedWeights);
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `utransformer-model-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }, [training.exportedWeights]);

  const handleImportWeights = useCallback(() => {
    const input = document.createElement('input');
    input.type = 'file';
    input.accept = '.json';
    input.onchange = async () => {
      const file = input.files?.[0];
      if (!file) return;
      const text = await file.text();
      const data = JSON.parse(text);
      if (data.config && data.corpus && data.weights) {
        setVisConfig({
          dModel: data.config.dModel,
          nLayers: data.config.nLayers,
          nHeads: data.config.nHeads,
          dFF: data.config.dFF,
        });
        training.importWeights(data);
      }
    };
    input.click();
  }, [training]);

  // Tutorial action handler
  const handleTutorialAction = useCallback((action: TutorialStep['action']) => {
    if (!action || action === 'none') return;
    switch (action) {
      case 'init': {
        const btn = document.querySelector('[data-tutorial="init-btn"]') as HTMLButtonElement | null;
        btn?.click();
        break;
      }
      case 'train': {
        const btn = document.querySelector('[data-tutorial="train-btn"]') as HTMLButtonElement | null;
        btn?.click();
        break;
      }
      case 'type': {
        const input = document.querySelector('[data-tutorial="pipeline-input"]') as HTMLInputElement | null;
        if (input) {
          const nativeSet = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set;
          if (nativeSet) {
            nativeSet.call(input, 'il gatto dorme');
            input.dispatchEvent(new Event('input', { bubbles: true }));
          }
        }
        break;
      }
      case 'analyze': {
        const btn = document.querySelector('[data-tutorial="analyze-btn"]') as HTMLButtonElement | null;
        btn?.click();
        break;
      }
    }
  }, []);

  // Watch tutorial step changes and switch tab accordingly
  const currentTutorialStep = tutorial.currentStep;
  if (currentTutorialStep?.tab && activeTab !== currentTutorialStep.tab) {
    Promise.resolve().then(() => setActiveTab(currentTutorialStep.tab as Tab));
  }

  return (
    <div
      className="h-screen flex overflow-hidden"
      style={{ background: COLORS.bg, color: COLORS.text }}
    >
      {/* Sidebar */}
      <div className="w-72 shrink-0" data-tutorial="control-panel">
        <ControlPanel
          status={training.status}
          metrics={training.metrics}
          lossHistory={training.lossHistory}
          modelInfo={training.modelInfo}
          error={training.error}
          autoStopReason={training.autoStopReason}
          onInit={handleInit}
          onStart={training.start}
          onStop={training.stop}
          onReset={training.reset}
          onGenerate={training.generate}
          onGetProbs={training.getProbs}
          onExportWeights={handleExportWeights}
          onImportWeights={handleImportWeights}
          sonification={sonification}
        />
      </div>

      {/* Main content */}
      <div className="flex-1 flex flex-col overflow-hidden">
        {/* Tab bar */}
        <div
          className="flex border-b shrink-0 overflow-x-auto items-center"
          style={{
            background: COLORS.bgPanel,
            borderColor: COLORS.border,
          }}
        >
          {TABS.map(tab => (
            <button
              key={tab.id}
              onClick={() => setActiveTab(tab.id)}
              className="px-3 py-2.5 text-[11px] font-medium whitespace-nowrap transition-colors"
              style={{
                color: activeTab === tab.id ? COLORS.cyan : COLORS.textDim,
                borderBottom: activeTab === tab.id
                  ? `2px solid ${COLORS.cyan}`
                  : '2px solid transparent',
                background: activeTab === tab.id ? COLORS.bgCard + '60' : 'transparent',
              }}
            >
              <span className="mr-1">{tab.icon}</span>
              {tab.label}
            </button>
          ))}

          {/* Tutorial button */}
          <div className="ml-auto px-3">
            <button
              onClick={tutorial.active ? tutorial.stop : tutorial.start}
              className="px-3 py-1.5 text-[11px] rounded font-bold transition-colors"
              style={{
                background: tutorial.active ? COLORS.cyan : 'transparent',
                color: tutorial.active ? '#000' : COLORS.cyan,
                border: `1px solid ${COLORS.cyan}60`,
              }}
            >
              {tutorial.active ? 'Esci tutorial' : 'Tutorial'}
            </button>
          </div>
        </div>

        {/* Tab content */}
        <div className="flex-1 overflow-auto">
          {activeTab === 'pipeline' && (
            <PipelineView
              forwardPassData={training.forwardPassData}
              onRun={training.runForwardPass}
              onGenerateStreaming={training.generateStreaming}
              onForwardPassAt={training.forwardPassAt}
              onGenerateFromBranch={training.generateFromBranch}
              onAutocomplete={training.autocomplete}
              autocompleteSuggestions={training.autocompleteSuggestions}
              streamingTokens={training.streamingTokens}
              isGenerating={training.isGenerating}
              inspectedAttention={training.inspectedAttention}
              branchTokens={training.branchTokens}
              isBranching={training.isBranching}
              generatedText={training.generatedText}
              generatedProbs={training.generatedProbs}
              generatedTokens={training.generatedTokens}
              tokenizer={training.modelInfo?.tokenizer ?? null}
              modelReady={training.status !== 'idle'}
              nLayers={visConfig.nLayers}
              nHeads={visConfig.nHeads}
              sonification={sonification}
            />
          )}

          {activeTab === 'tokens' && (
            <div className="p-4 space-y-6">
              <div>
                <SectionHeader
                  title="Training Corpus"
                  description="The model learns from this small set of Italian sentences with repetitive patterns. Word-level tokenization means every word and newline is a token."
                />
                <div
                  className="rounded p-3 font-mono text-xs leading-relaxed max-h-48 overflow-y-auto whitespace-pre-wrap"
                  style={{
                    background: COLORS.bgCard,
                    border: `1px solid ${COLORS.border}`,
                    color: COLORS.textDim,
                  }}
                >
                  {DEFAULT_CORPUS}
                </div>
                <p className="mt-1.5 text-xs" style={{ color: COLORS.textDim }}>
                  {DEFAULT_CORPUS.length} characters | {DEFAULT_CORPUS.split('\n').length} sentences
                </p>
              </div>
              <div>
                <SectionHeader
                  title="Tokenization & Vocabulary"
                  description="Each word gets a unique numeric ID. The model never sees text directly — only sequences of these IDs. Below, the sample phrase is shown token by token."
                />
                <TokenDisplay
                  text={sampleText}
                  tokenizer={training.modelInfo?.tokenizer ?? null}
                />
              </div>
            </div>
          )}

          {activeTab === 'embedding' && (
            <div className="h-full flex flex-col">
              <div className="p-4 pb-2">
                <SectionHeader
                  title={training.status === 'training' ? 'Embedding Space — Live Training' : 'Embedding Space (PCA 3D)'}
                  description={training.status === 'training'
                    ? 'Le parole si muovono nello spazio 3D formando cluster in tempo reale durante il training. Osserva come parole simili si avvicinano tra loro!'
                    : 'Each token is represented as a vector in d_model-dimensional space. PCA projects these vectors down to 3D for visualization. During training, similar tokens cluster together.'
                  }
                />
              </div>
              <div className="flex-1 min-h-0">
                {training.status === 'training' ? (
                  <TrainingParticles
                    tokenEmb={training.tokenEmb}
                    tokenizer={training.modelInfo?.tokenizer ?? null}
                    dModel={visConfig.dModel}
                    step={training.metrics?.step ?? 0}
                    loss={training.metrics?.loss ?? 0}
                    tokensPerSec={training.metrics?.tokensPerSec ?? 0}
                  />
                ) : (
                  <EmbeddingViz
                    tokenEmb={training.tokenEmb}
                    tokenizer={training.modelInfo?.tokenizer ?? null}
                    dModel={visConfig.dModel}
                  />
                )}
              </div>
            </div>
          )}

          {activeTab === 'attention' && (
            <div className="h-full flex flex-col">
              <div className="p-4 pb-2">
                <SectionHeader
                  title="Attention Patterns"
                  description="Self-attention lets each token attend to previous tokens. The heatmap shows attention weights (brighter = stronger attention). The causal mask prevents looking at future tokens."
                />
              </div>
              <div className="flex-1 min-h-0 grid grid-cols-2 gap-2 p-2">
                <div className="rounded overflow-hidden" style={{ background: COLORS.bgCard, border: `1px solid ${COLORS.border}` }}>
                  <div className="p-2 text-xs font-bold" style={{ color: COLORS.textDim, borderBottom: `1px solid ${COLORS.border}` }}>
                    Attention Heatmap
                  </div>
                  <AttentionHeatmap attentionWeights={training.attentionWeights} nLayers={visConfig.nLayers} nHeads={visConfig.nHeads} tokenizer={training.modelInfo?.tokenizer ?? null} inputText={sampleText} />
                </div>
                <div className="rounded overflow-hidden" style={{ background: COLORS.bgCard, border: `1px solid ${COLORS.border}` }}>
                  <div className="p-2 text-xs font-bold" style={{ color: COLORS.textDim, borderBottom: `1px solid ${COLORS.border}` }}>
                    Attention Arcs (3D)
                  </div>
                  <div className="h-[calc(100%-32px)]">
                    <AttentionArcs attentionWeights={training.attentionWeights} nLayers={visConfig.nLayers} nHeads={visConfig.nHeads} tokenizer={training.modelInfo?.tokenizer ?? null} inputText={sampleText} />
                  </div>
                </div>
              </div>
            </div>
          )}

          {activeTab === 'flow' && (
            <div className="h-full flex flex-col">
              <div className="p-4 pb-2">
                <SectionHeader
                  title="Transformer Architecture Flow"
                  description="Data flows bottom-to-top through the transformer. Each layer has Multi-Head Self-Attention and a Feed-Forward Network. Residual connections (dashed orange) let gradients flow directly."
                />
              </div>
              <div className="flex-1 min-h-0">
                <TransformerFlow nLayers={visConfig.nLayers} nHeads={visConfig.nHeads} dModel={visConfig.dModel} dFF={visConfig.dFF} inputText={sampleText} attentionWeights={training.attentionWeights} />
              </div>
            </div>
          )}

          {activeTab === 'probs' && (
            <div className="p-4">
              <SectionHeader
                title="Output Probability Distribution"
                description="For any given input sequence, the model predicts a probability distribution over the next word. Before training, probabilities are roughly uniform. After training, the model becomes confident about likely next words."
              />
              <div className="rounded mt-2" style={{ background: COLORS.bgCard, border: `1px solid ${COLORS.border}` }}>
                <ProbabilityBars distribution={training.probDistribution} />
              </div>
            </div>
          )}

          {activeTab === 'generation' && (
            <div className="p-4">
              <SectionHeader
                title="Text Generation"
                description="The model generates text autoregressively: it predicts the next word, samples from the distribution (controlled by temperature), appends it, and repeats. Colors indicate confidence."
              />
              <div className="rounded mt-2" style={{ background: COLORS.bgCard, border: `1px solid ${COLORS.border}` }}>
                <GenerationView seed="il gatto" generatedText={training.generatedText} generatedProbs={training.generatedProbs} generatedTokens={training.generatedTokens} tokenizer={training.modelInfo?.tokenizer ?? null} />
              </div>
            </div>
          )}

          {activeTab === 'perplexity' && (
            <div className="p-4">
              <SectionHeader
                title="Perplexity Meter"
                description="Incolla un testo e il modello ti dice quanto è 'sorpreso' da ogni parola. Verde = atteso, rosso = molto sorpreso. La perplexity misura quanto bene il modello predice il testo."
              />
              <PerplexityMeter
                perplexityData={training.perplexityData}
                onComputePerplexity={training.computePerplexity}
                modelReady={training.status !== 'idle'}
              />
            </div>
          )}

          {activeTab === 'gradients' && (
            <div className="p-4">
              <SectionHeader
                title="Gradient Heatmap"
                description="Durante il training, questa vista mostra quanto ogni gruppo di pesi sta cambiando. Più luminoso = gradiente più forte = il modello sta imparando di più in quel componente."
              />
              <GradientHeatmap
                gradientNorms={training.gradientNorms}
                nLayers={visConfig.nLayers}
              />
            </div>
          )}
        </div>
      </div>

      {/* Tutorial overlay */}
      <TutorialOverlay
        active={tutorial.active}
        step={tutorial.currentStep}
        stepIndex={tutorial.stepIndex}
        totalSteps={tutorial.totalSteps}
        onNext={tutorial.next}
        onPrev={tutorial.prev}
        onSkip={tutorial.stop}
        onAction={handleTutorialAction}
      />
    </div>
  );
}

function SectionHeader({ title, description }: { title: string; description: string }) {
  return (
    <div className="mb-3">
      <h2 className="text-base font-bold" style={{ color: COLORS.textBright }}>{title}</h2>
      <p className="text-xs mt-1 leading-relaxed max-w-2xl" style={{ color: COLORS.textDim }}>{description}</p>
    </div>
  );
}

export default App;
