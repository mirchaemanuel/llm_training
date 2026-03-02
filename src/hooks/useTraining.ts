import { useCallback, useEffect, useRef, useState } from 'react';
import type { TrainingConfig, WorkerOutMessage, ForwardPassResult, StreamingToken, ForwardPassAtResult } from '../worker/training.worker';

export interface TrainingMetrics {
  step: number;
  loss: number;
  lr: number;
  tokensPerSec: number;
  elapsed: number;
}

export interface ModelInfo {
  vocabSize: number;
  totalParams: number;
  paramsBreakdown: {
    embedding: number;
    attentionPerLayer: number;
    ffnPerLayer: number;
    layerNormPerLayer: number;
    outputHead: number;
    total: number;
  };
  tokenizer: { tokenToId: Record<string, number>; idToToken: string[] };
}

export type TrainingStatus = 'idle' | 'initialized' | 'training' | 'stopped' | 'converged';

export function useTraining() {
  const workerRef = useRef<Worker | null>(null);
  const [status, setStatus] = useState<TrainingStatus>('idle');
  const [metrics, setMetrics] = useState<TrainingMetrics | null>(null);
  const [lossHistory, setLossHistory] = useState<number[]>([]);
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [attentionWeights, setAttentionWeights] = useState<Float32Array[][] | null>(null);
  const [tokenEmb, setTokenEmb] = useState<Float32Array | null>(null);
  const [generatedText, setGeneratedText] = useState<string>('');
  const [generatedProbs, setGeneratedProbs] = useState<number[][]>([]);
  const [generatedTokens, setGeneratedTokens] = useState<number[]>([]);
  const [probDistribution, setProbDistribution] = useState<{ token: string; prob: number }[]>([]);
  const [forwardPassData, setForwardPassData] = useState<ForwardPassResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [autoStopReason, setAutoStopReason] = useState<string | null>(null);

  // F1: Streaming generation state
  const [streamingTokens, setStreamingTokens] = useState<StreamingToken[]>([]);
  const [isGenerating, setIsGenerating] = useState(false);

  // F2: Interactive exploration state
  const [inspectedAttention, setInspectedAttention] = useState<ForwardPassAtResult | null>(null);
  const [branchTokens, setBranchTokens] = useState<StreamingToken[]>([]);
  const [isBranching, setIsBranching] = useState(false);

  // Save/Load
  const [exportedWeights, setExportedWeights] = useState<{ config: TrainingConfig; corpus: string; weights: number[][] } | null>(null);

  // Perplexity
  const [perplexityData, setPerplexityData] = useState<{ word: string; perplexity: number; logProb: number }[] | null>(null);

  // Autocomplete
  const [autocompleteSuggestions, setAutocompleteSuggestions] = useState<{ word: string; prob: number }[]>([]);

  // Gradient norms
  const [gradientNorms, setGradientNorms] = useState<number[] | null>(null);

  // Initialize worker
  useEffect(() => {
    const worker = new Worker(
      new URL('../worker/training.worker.ts', import.meta.url),
      { type: 'module' }
    );
    workerRef.current = worker;

    worker.onmessage = (e: MessageEvent<WorkerOutMessage>) => {
      const msg = e.data;
      switch (msg.type) {
        case 'initialized':
          setModelInfo({
            vocabSize: msg.vocabSize,
            totalParams: msg.totalParams,
            paramsBreakdown: msg.paramsBreakdown,
            tokenizer: msg.tokenizer,
          });
          setStatus('initialized');
          setError(null);
          break;
        case 'step':
          setMetrics({
            step: msg.step,
            loss: msg.loss,
            lr: msg.lr,
            tokensPerSec: msg.tokensPerSec,
            elapsed: msg.elapsed,
          });
          setLossHistory(prev => {
            const next = [...prev, msg.loss];
            if (next.length > 500) return next.slice(-500);
            return next;
          });
          if (msg.attentionWeights) setAttentionWeights(msg.attentionWeights);
          if (msg.tokenEmb) setTokenEmb(msg.tokenEmb);
          if (msg.gradientNorms) setGradientNorms(msg.gradientNorms);
          break;
        case 'stopped':
          setStatus('stopped');
          break;
        case 'autoStopped':
          setStatus('converged');
          setAutoStopReason(msg.reason);
          break;
        case 'generated':
          setGeneratedText(msg.text);
          setGeneratedProbs(msg.probs);
          setGeneratedTokens(msg.tokens);
          break;
        case 'probs':
          setProbDistribution(msg.distribution);
          break;
        case 'forwardPassResult':
          setForwardPassData(msg.data);
          break;
        case 'generatedToken':
          setStreamingTokens(prev => [...prev, msg.token]);
          break;
        case 'generationDone':
          setIsGenerating(false);
          break;
        case 'forwardPassAtResult':
          setInspectedAttention(msg.data);
          break;
        case 'branchGeneratedToken':
          setBranchTokens(prev => [...prev, msg.token]);
          break;
        case 'branchGenerationDone':
          setIsBranching(false);
          break;
        case 'weightsExported':
          setExportedWeights(msg.data);
          break;
        case 'perplexityResult':
          setPerplexityData(msg.tokens);
          break;
        case 'autocompleteResult':
          setAutocompleteSuggestions(msg.suggestions);
          break;
        case 'error':
          setError(msg.message);
          break;
      }
    };

    return () => { worker.terminate(); };
  }, []);

  const init = useCallback((config: TrainingConfig, corpus: string) => {
    setLossHistory([]);
    setMetrics(null);
    setAttentionWeights(null);
    setTokenEmb(null);
    setAutoStopReason(null);
    workerRef.current?.postMessage({ cmd: 'init', config, corpus });
  }, []);

  const start = useCallback(() => {
    setStatus('training');
    setAutoStopReason(null);
    workerRef.current?.postMessage({ cmd: 'start' });
  }, []);

  const stop = useCallback(() => {
    workerRef.current?.postMessage({ cmd: 'stop' });
  }, []);

  const generate = useCallback((seed: string, maxLen: number, temperature: number, topK: number) => {
    workerRef.current?.postMessage({ cmd: 'generate', seed, maxLen, temperature, topK });
  }, []);

  const getProbs = useCallback((seed: string) => {
    workerRef.current?.postMessage({ cmd: 'getProbs', seed });
  }, []);

  const runForwardPass = useCallback((text: string) => {
    workerRef.current?.postMessage({ cmd: 'forwardPass', text });
  }, []);

  const generateStreaming = useCallback((seed: string, maxLen: number, temperature: number, topK: number) => {
    setStreamingTokens([]);
    setIsGenerating(true);
    setBranchTokens([]);
    setInspectedAttention(null);
    workerRef.current?.postMessage({ cmd: 'generateStreaming', seed, maxLen, temperature, topK });
  }, []);

  const forwardPassAt = useCallback((tokenIds: number[], position: number) => {
    setInspectedAttention(null);
    workerRef.current?.postMessage({ cmd: 'forwardPassAt', tokenIds, position });
  }, []);

  const generateFromBranch = useCallback((seedIds: number[], branchPosition: number, altTokenId: number, maxLen: number, temperature: number, topK: number) => {
    setBranchTokens([]);
    setIsBranching(true);
    workerRef.current?.postMessage({ cmd: 'generateFromBranch', seedIds, branchPosition, altTokenId, maxLen, temperature, topK });
  }, []);

  const exportWeights = useCallback(() => {
    workerRef.current?.postMessage({ cmd: 'exportWeights' });
  }, []);

  const importWeights = useCallback((data: { config: TrainingConfig; corpus: string; weights: number[][] }) => {
    workerRef.current?.postMessage({ cmd: 'importWeights', data });
  }, []);

  const computePerplexity = useCallback((text: string) => {
    setPerplexityData(null);
    workerRef.current?.postMessage({ cmd: 'computePerplexity', text });
  }, []);

  const autocomplete = useCallback((text: string) => {
    workerRef.current?.postMessage({ cmd: 'autocomplete', text });
  }, []);

  const reset = useCallback(() => {
    workerRef.current?.postMessage({ cmd: 'reset' });
    setStatus('idle');
    setMetrics(null);
    setLossHistory([]);
    setModelInfo(null);
    setAttentionWeights(null);
    setTokenEmb(null);
    setGeneratedText('');
    setGeneratedProbs([]);
    setGeneratedTokens([]);
    setProbDistribution([]);
    setAutoStopReason(null);
    setForwardPassData(null);
    setStreamingTokens([]);
    setIsGenerating(false);
    setInspectedAttention(null);
    setBranchTokens([]);
    setIsBranching(false);
    setExportedWeights(null);
    setPerplexityData(null);
    setAutocompleteSuggestions([]);
    setGradientNorms(null);
  }, []);

  return {
    status, metrics, lossHistory, modelInfo,
    attentionWeights, tokenEmb,
    generatedText, generatedProbs, generatedTokens,
    probDistribution, forwardPassData, error, autoStopReason,
    streamingTokens, isGenerating,
    inspectedAttention, branchTokens, isBranching,
    exportedWeights, perplexityData, autocompleteSuggestions, gradientNorms,
    init, start, stop, generate, getProbs, runForwardPass, reset,
    generateStreaming, forwardPassAt, generateFromBranch,
    exportWeights, importWeights, computePerplexity, autocomplete,
  };
}
