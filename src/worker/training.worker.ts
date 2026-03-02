import { WordTokenizer } from './transformer/tokenizer';
import { TransformerModel, type TransformerConfig } from './transformer/model';
import { AdamW, lrSchedule } from './transformer/optimizer';

// ─── Message types ───

export interface TrainingConfig {
  dModel: number;
  nLayers: number;
  nHeads: number;
  dFF: number;
  contextLength: number;
  learningRate: number;
  batchSize: number;
  totalSteps: number;
  warmupSteps: number;
}

export type WorkerInMessage =
  | { cmd: 'init'; config: TrainingConfig; corpus: string }
  | { cmd: 'start' }
  | { cmd: 'stop' }
  | { cmd: 'generate'; seed: string; maxLen: number; temperature: number; topK: number }
  | { cmd: 'generateStreaming'; seed: string; maxLen: number; temperature: number; topK: number }
  | { cmd: 'forwardPassAt'; tokenIds: number[]; position: number }
  | { cmd: 'generateFromBranch'; seedIds: number[]; branchPosition: number; altTokenId: number; maxLen: number; temperature: number; topK: number }
  | { cmd: 'getProbs'; seed: string }
  | { cmd: 'forwardPass'; text: string }
  | { cmd: 'reset' }
  | { cmd: 'exportWeights' }
  | { cmd: 'importWeights'; data: { config: TrainingConfig; corpus: string; weights: number[][] } }
  | { cmd: 'computePerplexity'; text: string }
  | { cmd: 'autocomplete'; text: string };

export interface ForwardPassResult {
  // Step 1: Tokenization
  tokens: { token: string; id: number }[];
  // Step 2: Embedding vectors (first 8 dims for display)
  embeddings: number[][];
  // Step 3: Attention weights per layer per head
  attentionWeights: number[][][]; // [layer][head][seqLen*seqLen]
  // Step 4: Output probabilities (top 15)
  outputProbs: { token: string; prob: number }[];
  // Overall
  seqLen: number;
  vocabSize: number;
}

export interface StreamingToken {
  tokenId: number;
  tokenWord: string;
  topK: { tokenId: number; word: string; prob: number }[];
  sequenceSoFar: number[];
}

export interface ForwardPassAtResult {
  attentionWeights: number[][][]; // [layer][head][seqLen*seqLen]
  probs: { token: string; prob: number; tokenId: number }[];
  seqLen: number;
}

export type WorkerOutMessage =
  | { type: 'initialized'; vocabSize: number; totalParams: number; paramsBreakdown: ReturnType<TransformerModel['countParamsBreakdown']>; tokenizer: ReturnType<WordTokenizer['serialize']> }
  | { type: 'step'; step: number; loss: number; lr: number; tokensPerSec: number; elapsed: number; attentionWeights?: Float32Array[][]; tokenEmb?: Float32Array; posEmb?: Float32Array; gradientNorms?: number[] }
  | { type: 'stopped'; step: number }
  | { type: 'generated'; text: string; probs: number[][]; tokens: number[] }
  | { type: 'generatedToken'; token: StreamingToken }
  | { type: 'generationDone'; totalTokens: number }
  | { type: 'forwardPassAtResult'; data: ForwardPassAtResult }
  | { type: 'branchGeneratedToken'; token: StreamingToken }
  | { type: 'branchGenerationDone'; totalTokens: number }
  | { type: 'probs'; distribution: { token: string; prob: number }[] }
  | { type: 'forwardPassResult'; data: ForwardPassResult }
  | { type: 'autoStopped'; reason: string; step: number }
  | { type: 'weightsExported'; data: { config: TrainingConfig; corpus: string; weights: number[][] } }
  | { type: 'perplexityResult'; tokens: { word: string; perplexity: number; logProb: number }[] }
  | { type: 'autocompleteResult'; suggestions: { word: string; prob: number }[] }
  | { type: 'error'; message: string };

// ─── State ───

let tokenizer: WordTokenizer | null = null;
let model: TransformerModel | null = null;
let optimizer: AdamW | null = null;
let config: TrainingConfig | null = null;
let encodedCorpus: Int32Array | null = null;
let running = false;
let currentStep = 0;
let currentCorpus = '';

// ─── Handlers ───

function handleInit(cfg: TrainingConfig, corpus: string) {
  config = cfg;
  currentCorpus = corpus;
  tokenizer = new WordTokenizer(corpus);
  encodedCorpus = tokenizer.encode(corpus);

  const modelConfig: TransformerConfig = {
    vocabSize: tokenizer.vocabSize,
    dModel: cfg.dModel,
    nLayers: cfg.nLayers,
    nHeads: cfg.nHeads,
    dFF: cfg.dFF,
    contextLength: cfg.contextLength,
  };

  model = new TransformerModel(modelConfig);
  optimizer = new AdamW(
    model.getAllParams(),
    cfg.learningRate,
    0.9, 0.999, 1e-8, 0.01
  );
  currentStep = 0;

  const msg: WorkerOutMessage = {
    type: 'initialized',
    vocabSize: tokenizer.vocabSize,
    totalParams: model.countParams(),
    paramsBreakdown: model.countParamsBreakdown(),
    tokenizer: tokenizer.serialize(),
  };
  self.postMessage(msg);
}

function getRandomBatch(): Int32Array {
  if (!encodedCorpus || !config) throw new Error('Not initialized');
  const seqLen = config.contextLength;
  // +1 because we need target for the last input token
  const maxStart = encodedCorpus.length - seqLen - 1;
  const start = Math.floor(Math.random() * Math.max(1, maxStart));
  return encodedCorpus.subarray(start, start + seqLen + 1);
}

async function handleStart() {
  if (!model || !optimizer || !config || !tokenizer) {
    self.postMessage({ type: 'error', message: 'Model not initialized' } as WorkerOutMessage);
    return;
  }

  running = true;
  const startTime = Date.now();
  const lossHistory: number[] = [];
  const SNAPSHOT_INTERVAL = 3;
  const SMOOTH_WINDOW = 100;
  const CONVERGENCE_DELTA = 0.0005;

  while (running && currentStep < config.totalSteps) {
    const batch = getRandomBatch();
    const seqLen = config.contextLength;

    const { loss, attentionWeights } = model.trainStep(batch, seqLen);

    // LR schedule
    const lr = lrSchedule(currentStep, config.warmupSteps, config.totalSteps, config.learningRate);
    optimizer.step(model.getAllParams(), model.getAllGrads(), lr);
    currentStep++;

    // Track loss
    lossHistory.push(loss);

    // Build message
    const elapsed = (Date.now() - startTime) / 1000;
    const tokensPerSec = (currentStep * seqLen) / elapsed;

    const isSnapshot = currentStep % SNAPSHOT_INTERVAL === 0;

    const msg: WorkerOutMessage = {
      type: 'step',
      step: currentStep,
      loss,
      lr,
      tokensPerSec,
      elapsed,
    };

    if (isSnapshot) {
      msg.attentionWeights = attentionWeights;
      const snapshot = model.getWeightsSnapshot();
      msg.tokenEmb = snapshot.tokenEmb;
      msg.posEmb = snapshot.posEmb;
      // Gradient norms for heatmap
      const grads = model.getAllGrads();
      msg.gradientNorms = grads.map(g => {
        let sum = 0;
        for (let i = 0; i < g.length; i++) sum += g[i] * g[i];
        return Math.sqrt(sum);
      });
    }

    self.postMessage(msg);

    // Auto-stop check
    if (lossHistory.length >= SMOOTH_WINDOW) {
      const recent = lossHistory.slice(-SMOOTH_WINDOW);
      const oldAvg = recent.slice(0, SMOOTH_WINDOW / 2).reduce((a, b) => a + b, 0) / (SMOOTH_WINDOW / 2);
      const newAvg = recent.slice(SMOOTH_WINDOW / 2).reduce((a, b) => a + b, 0) / (SMOOTH_WINDOW / 2);
      if (Math.abs(oldAvg - newAvg) < CONVERGENCE_DELTA && currentStep > 500) {
        running = false;
        self.postMessage({
          type: 'autoStopped',
          reason: `Loss converged (delta: ${Math.abs(oldAvg - newAvg).toFixed(5)})`,
          step: currentStep,
        } as WorkerOutMessage);
        return;
      }
    }

    // Yield to allow message processing every step
    if (currentStep % 5 === 0) {
      await new Promise(r => setTimeout(r, 0));
    }
  }

  running = false;
  self.postMessage({ type: 'stopped', step: currentStep } as WorkerOutMessage);
}

function handleGenerate(seed: string, maxLen: number, temperature: number, topK: number) {
  if (!model || !tokenizer) {
    self.postMessage({ type: 'error', message: 'Model not initialized' } as WorkerOutMessage);
    return;
  }

  const seedIds = tokenizer.encode(seed);
  const { ids, probs } = model.generate(seedIds, maxLen, temperature, topK);

  const probArrays = probs.map(p => Array.from(p));
  self.postMessage({
    type: 'generated',
    text: tokenizer.decode(ids),
    probs: probArrays,
    tokens: Array.from(ids),
  } as WorkerOutMessage);
}

function handleGetProbs(seed: string) {
  if (!model || !tokenizer) {
    self.postMessage({ type: 'error', message: 'Model not initialized' } as WorkerOutMessage);
    return;
  }

  const seedIds = tokenizer.encode(seed);
  if (seedIds.length === 0) return;

  const fwd = model.forward(seedIds, seedIds.length);
  const lastOff = (seedIds.length - 1) * tokenizer.vocabSize;
  const logits = new Float32Array(tokenizer.vocabSize);
  for (let v = 0; v < tokenizer.vocabSize; v++) {
    logits[v] = fwd.logits[lastOff + v];
  }

  // Softmax
  let max = -Infinity;
  for (let v = 0; v < logits.length; v++) {
    if (logits[v] > max) max = logits[v];
  }
  let sum = 0;
  for (let v = 0; v < logits.length; v++) {
    logits[v] = Math.exp(logits[v] - max);
    sum += logits[v];
  }

  const distribution: { token: string; prob: number }[] = [];
  for (let v = 0; v < logits.length; v++) {
    distribution.push({ token: tokenizer.idToToken[v], prob: logits[v] / sum });
  }
  distribution.sort((a, b) => b.prob - a.prob);

  self.postMessage({ type: 'probs', distribution } as WorkerOutMessage);
}

function handleForwardPass(text: string) {
  if (!model || !tokenizer) {
    self.postMessage({ type: 'error', message: 'Model not initialized' } as WorkerOutMessage);
    return;
  }

  if (text.trim().length === 0) {
    self.postMessage({ type: 'error', message: 'Empty input' } as WorkerOutMessage);
    return;
  }

  // Encode text, then truncate to context length
  const allIds = tokenizer.encode(text);
  const maxLen = config?.contextLength ?? 64;
  const seedIds = allIds.length > maxLen ? allIds.subarray(0, maxLen) : allIds;
  const seqLen = seedIds.length;

  // Step 1: Tokenization — use tokenize() to get word-level tokens
  const allTokenized = tokenizer.tokenize(text);
  const tokens = allTokenized.slice(0, seqLen);

  // Step 2: Run forward pass
  const fwd = model.forward(seedIds, seqLen);

  // Step 3: Extract embeddings (first 8 dims for compact display)
  const dModel = model.config.dModel;
  const dimsToShow = Math.min(8, dModel);
  const embeddings: number[][] = [];
  for (let t = 0; t < seqLen; t++) {
    const vec: number[] = [];
    for (let d = 0; d < dimsToShow; d++) {
      vec.push(fwd.embedded[t * dModel + d]);
    }
    embeddings.push(vec);
  }

  // Step 4: Attention weights (convert Float32Array to plain arrays)
  const attentionWeights: number[][][] = fwd.allAttentionWeights.map(layer =>
    layer.map(head => Array.from(head))
  );

  // Step 5: Output probabilities for last position
  const vocabSize = tokenizer.vocabSize;
  const lastOff = (seqLen - 1) * vocabSize;
  const logits = new Float32Array(vocabSize);
  for (let v = 0; v < vocabSize; v++) {
    logits[v] = fwd.logits[lastOff + v];
  }
  let max = -Infinity;
  for (let v = 0; v < vocabSize; v++) {
    if (logits[v] > max) max = logits[v];
  }
  let sum = 0;
  for (let v = 0; v < vocabSize; v++) {
    logits[v] = Math.exp(logits[v] - max);
    sum += logits[v];
  }
  const outputProbs: { token: string; prob: number }[] = [];
  for (let v = 0; v < vocabSize; v++) {
    outputProbs.push({ token: tokenizer.idToToken[v], prob: logits[v] / sum });
  }
  outputProbs.sort((a, b) => b.prob - a.prob);

  const result: ForwardPassResult = {
    tokens,
    embeddings,
    attentionWeights,
    outputProbs: outputProbs.slice(0, 15),
    seqLen,
    vocabSize,
  };

  self.postMessage({ type: 'forwardPassResult', data: result } as WorkerOutMessage);
}

// ─── Streaming generation (F1) ───

function sampleFromLogits(
  logits: Float32Array, vocabSize: number, temperature: number, topK: number
): { sampledId: number; probs: Float32Array } {
  const scaled = new Float32Array(vocabSize);
  for (let v = 0; v < vocabSize; v++) {
    scaled[v] = logits[v] / Math.max(temperature, 1e-8);
  }

  // Top-K filtering
  if (topK > 0 && topK < vocabSize) {
    const sorted = Array.from(scaled).map((v, i) => ({ v, i })).sort((a, b) => b.v - a.v);
    const threshold = sorted[topK - 1].v;
    for (let v = 0; v < vocabSize; v++) {
      if (scaled[v] < threshold) scaled[v] = -1e9;
    }
  }

  // Softmax
  let maxVal = -Infinity;
  for (let v = 0; v < vocabSize; v++) {
    if (scaled[v] > maxVal) maxVal = scaled[v];
  }
  let sum = 0;
  for (let v = 0; v < vocabSize; v++) {
    scaled[v] = Math.exp(scaled[v] - maxVal);
    sum += scaled[v];
  }
  for (let v = 0; v < vocabSize; v++) scaled[v] /= sum;

  // Sample
  const r = Math.random();
  let cumulative = 0;
  let sampled = 0;
  for (let v = 0; v < vocabSize; v++) {
    cumulative += scaled[v];
    if (r < cumulative) { sampled = v; break; }
  }

  return { sampledId: sampled, probs: scaled };
}

function getTopKFromProbs(probs: Float32Array, vocabSize: number, k: number): { tokenId: number; word: string; prob: number }[] {
  if (!tokenizer) return [];
  const items = Array.from(probs).map((p, i) => ({ tokenId: i, word: tokenizer!.idToToken[i], prob: p }));
  items.sort((a, b) => b.prob - a.prob);
  return items.slice(0, k);
}

async function handleGenerateStreaming(seed: string, maxLen: number, temperature: number, topK: number) {
  if (!model || !tokenizer) {
    self.postMessage({ type: 'error', message: 'Model not initialized' } as WorkerOutMessage);
    return;
  }

  const { vocabSize, contextLength } = model.config;
  const seedIds = tokenizer.encode(seed);
  let current = new Int32Array(seedIds);

  for (let step = 0; step < maxLen; step++) {
    if (current.length > contextLength) {
      current = current.subarray(current.length - contextLength);
    }

    const fwd = model.forward(current, current.length);
    const lastOff = (current.length - 1) * vocabSize;
    const lastLogits = new Float32Array(vocabSize);
    for (let v = 0; v < vocabSize; v++) {
      lastLogits[v] = fwd.logits[lastOff + v];
    }

    const { sampledId, probs } = sampleFromLogits(lastLogits, vocabSize, temperature, topK);
    const topKItems = getTopKFromProbs(probs, vocabSize, 5);

    const sequenceSoFar = Array.from(current);
    sequenceSoFar.push(sampledId);

    const token: StreamingToken = {
      tokenId: sampledId,
      tokenWord: tokenizer.idToToken[sampledId],
      topK: topKItems,
      sequenceSoFar,
    };

    self.postMessage({ type: 'generatedToken', token } as WorkerOutMessage);

    // Append to current
    const next = new Int32Array(current.length + 1);
    next.set(current);
    next[current.length] = sampledId;
    current = next;

    // Yield to UI thread
    await new Promise(r => setTimeout(r, 0));
  }

  self.postMessage({ type: 'generationDone', totalTokens: maxLen } as WorkerOutMessage);
}

// ─── Forward pass at position (F2) ───

function handleForwardPassAt(tokenIds: number[], position: number) {
  if (!model || !tokenizer) {
    self.postMessage({ type: 'error', message: 'Model not initialized' } as WorkerOutMessage);
    return;
  }

  const ids = new Int32Array(tokenIds);
  const seqLen = ids.length;
  const fwd = model.forward(ids, seqLen);
  const { vocabSize } = model.config;

  // Extract attention weights
  const attentionWeights: number[][][] = fwd.allAttentionWeights.map(layer =>
    layer.map(head => Array.from(head))
  );

  // Get probs at the requested position
  const posOff = position * vocabSize;
  const logits = new Float32Array(vocabSize);
  for (let v = 0; v < vocabSize; v++) {
    logits[v] = fwd.logits[posOff + v];
  }

  let max = -Infinity;
  for (let v = 0; v < vocabSize; v++) {
    if (logits[v] > max) max = logits[v];
  }
  let sum = 0;
  for (let v = 0; v < vocabSize; v++) {
    logits[v] = Math.exp(logits[v] - max);
    sum += logits[v];
  }

  const probs: { token: string; prob: number; tokenId: number }[] = [];
  for (let v = 0; v < vocabSize; v++) {
    probs.push({ token: tokenizer.idToToken[v], prob: logits[v] / sum, tokenId: v });
  }
  probs.sort((a, b) => b.prob - a.prob);

  const result: ForwardPassAtResult = {
    attentionWeights,
    probs: probs.slice(0, 10),
    seqLen,
  };

  self.postMessage({ type: 'forwardPassAtResult', data: result } as WorkerOutMessage);
}

// ─── Branch generation (F2) ───

async function handleGenerateFromBranch(
  seedIds: number[], branchPosition: number, altTokenId: number,
  maxLen: number, temperature: number, topK: number
) {
  if (!model || !tokenizer) {
    self.postMessage({ type: 'error', message: 'Model not initialized' } as WorkerOutMessage);
    return;
  }

  const { vocabSize, contextLength } = model.config;

  // Build the branched sequence: seed up to branchPosition + altToken
  const branchedSeed = seedIds.slice(0, branchPosition + 1);
  branchedSeed[branchPosition] = altTokenId;
  let current = new Int32Array(branchedSeed);

  for (let step = 0; step < maxLen; step++) {
    if (current.length > contextLength) {
      current = current.subarray(current.length - contextLength);
    }

    const fwd = model.forward(current, current.length);
    const lastOff = (current.length - 1) * vocabSize;
    const lastLogits = new Float32Array(vocabSize);
    for (let v = 0; v < vocabSize; v++) {
      lastLogits[v] = fwd.logits[lastOff + v];
    }

    const { sampledId, probs } = sampleFromLogits(lastLogits, vocabSize, temperature, topK);
    const topKItems = getTopKFromProbs(probs, vocabSize, 5);

    const sequenceSoFar = Array.from(current);
    sequenceSoFar.push(sampledId);

    const token: StreamingToken = {
      tokenId: sampledId,
      tokenWord: tokenizer.idToToken[sampledId],
      topK: topKItems,
      sequenceSoFar,
    };

    self.postMessage({ type: 'branchGeneratedToken', token } as WorkerOutMessage);

    const next = new Int32Array(current.length + 1);
    next.set(current);
    next[current.length] = sampledId;
    current = next;

    await new Promise(r => setTimeout(r, 0));
  }

  self.postMessage({ type: 'branchGenerationDone', totalTokens: maxLen } as WorkerOutMessage);
}

// ─── Export/Import weights ───

function handleExportWeights() {
  if (!model || !config || !tokenizer) {
    self.postMessage({ type: 'error', message: 'Model not initialized' } as WorkerOutMessage);
    return;
  }
  const allParams = model.getAllParams();
  const weights = allParams.map(p => Array.from(p));
  // We need to reconstruct the corpus from the tokenizer — store it during init
  self.postMessage({
    type: 'weightsExported',
    data: { config, corpus: currentCorpus, weights },
  } as WorkerOutMessage);
}

function handleImportWeights(data: { config: TrainingConfig; corpus: string; weights: number[][] }) {
  // Re-init with the same config and corpus
  handleInit(data.config, data.corpus);
  // Then overwrite the weights
  if (!model) return;
  const allParams = model.getAllParams();
  for (let i = 0; i < allParams.length && i < data.weights.length; i++) {
    const src = data.weights[i];
    const dst = allParams[i];
    for (let j = 0; j < dst.length && j < src.length; j++) {
      dst[j] = src[j];
    }
  }
}

// ─── Perplexity computation ───

function handleComputePerplexity(text: string) {
  if (!model || !tokenizer) {
    self.postMessage({ type: 'error', message: 'Model not initialized' } as WorkerOutMessage);
    return;
  }
  const ids = tokenizer.encode(text);
  if (ids.length < 2) {
    self.postMessage({ type: 'error', message: 'Text too short for perplexity' } as WorkerOutMessage);
    return;
  }
  const maxLen = config?.contextLength ?? 64;
  const seqIds = ids.length > maxLen ? ids.subarray(0, maxLen) : ids;
  const seqLen = seqIds.length;
  const fwd = model.forward(seqIds, seqLen);
  const vocabSize = tokenizer.vocabSize;

  const tokens: { word: string; perplexity: number; logProb: number }[] = [];
  // For each position t (starting from 1), compute -log(p(token_t | token_0..t-1))
  for (let t = 1; t < seqLen; t++) {
    const off = (t - 1) * vocabSize;
    const logits = new Float32Array(vocabSize);
    for (let v = 0; v < vocabSize; v++) logits[v] = fwd.logits[off + v];
    // Softmax
    let mx = -Infinity;
    for (let v = 0; v < vocabSize; v++) if (logits[v] > mx) mx = logits[v];
    let sm = 0;
    for (let v = 0; v < vocabSize; v++) { logits[v] = Math.exp(logits[v] - mx); sm += logits[v]; }
    const prob = logits[seqIds[t]] / sm;
    const logProb = Math.log(prob + 1e-10);
    const perplexity = Math.exp(-logProb);
    tokens.push({
      word: tokenizer.idToToken[seqIds[t]],
      perplexity,
      logProb,
    });
  }
  self.postMessage({ type: 'perplexityResult', tokens } as WorkerOutMessage);
}

// ─── Autocomplete ───

function handleAutocomplete(text: string) {
  if (!model || !tokenizer) {
    self.postMessage({ type: 'error', message: 'Model not initialized' } as WorkerOutMessage);
    return;
  }
  const ids = tokenizer.encode(text);
  if (ids.length === 0) {
    self.postMessage({ type: 'autocompleteResult', suggestions: [] } as WorkerOutMessage);
    return;
  }
  const maxLen = config?.contextLength ?? 64;
  const seqIds = ids.length > maxLen ? ids.subarray(ids.length - maxLen) : ids;
  const fwd = model.forward(seqIds, seqIds.length);
  const vocabSize = tokenizer.vocabSize;
  const lastOff = (seqIds.length - 1) * vocabSize;
  const logits = new Float32Array(vocabSize);
  for (let v = 0; v < vocabSize; v++) logits[v] = fwd.logits[lastOff + v];
  // Softmax
  let mx = -Infinity;
  for (let v = 0; v < vocabSize; v++) if (logits[v] > mx) mx = logits[v];
  let sm = 0;
  for (let v = 0; v < vocabSize; v++) { logits[v] = Math.exp(logits[v] - mx); sm += logits[v]; }
  const suggestions: { word: string; prob: number }[] = [];
  for (let v = 0; v < vocabSize; v++) {
    suggestions.push({ word: tokenizer.idToToken[v], prob: logits[v] / sm });
  }
  suggestions.sort((a, b) => b.prob - a.prob);
  self.postMessage({ type: 'autocompleteResult', suggestions: suggestions.slice(0, 5) } as WorkerOutMessage);
}

// ─── Message listener ───

self.onmessage = (e: MessageEvent<WorkerInMessage>) => {
  const msg = e.data;
  switch (msg.cmd) {
    case 'init':
      handleInit(msg.config, msg.corpus);
      break;
    case 'start':
      handleStart();
      break;
    case 'stop':
      running = false;
      break;
    case 'generate':
      handleGenerate(msg.seed, msg.maxLen, msg.temperature, msg.topK);
      break;
    case 'generateStreaming':
      handleGenerateStreaming(msg.seed, msg.maxLen, msg.temperature, msg.topK);
      break;
    case 'forwardPassAt':
      handleForwardPassAt(msg.tokenIds, msg.position);
      break;
    case 'generateFromBranch':
      handleGenerateFromBranch(msg.seedIds, msg.branchPosition, msg.altTokenId, msg.maxLen, msg.temperature, msg.topK);
      break;
    case 'getProbs':
      handleGetProbs(msg.seed);
      break;
    case 'forwardPass':
      handleForwardPass(msg.text);
      break;
    case 'reset':
      running = false;
      model = null;
      optimizer = null;
      currentStep = 0;
      break;
    case 'exportWeights':
      handleExportWeights();
      break;
    case 'importWeights':
      handleImportWeights(msg.data);
      break;
    case 'computePerplexity':
      handleComputePerplexity(msg.text);
      break;
    case 'autocomplete':
      handleAutocomplete(msg.text);
      break;
  }
};
