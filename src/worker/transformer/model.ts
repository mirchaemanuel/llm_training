import {
  zeros, randn, matmul, matmulTransA, matmulTransB,
  gelu, geluBackward, softmax, softmaxBackward,
  layerNorm, layerNormBackward, addInPlace,
  crossEntropyLoss, type LayerNormCache
} from './math';

// ─── Config ───

export interface TransformerConfig {
  vocabSize: number;
  dModel: number;
  nLayers: number;
  nHeads: number;
  dFF: number;
  contextLength: number;
}

// ─── Parameter types ───

export interface LayerParams {
  // Attention
  ln1Gamma: Float32Array; ln1Beta: Float32Array;
  Wq: Float32Array; Wk: Float32Array; Wv: Float32Array;
  Bq: Float32Array; Bk: Float32Array; Bv: Float32Array;
  Wo: Float32Array; Bo: Float32Array;
  // FFN
  ln2Gamma: Float32Array; ln2Beta: Float32Array;
  W1: Float32Array; B1: Float32Array;
  W2: Float32Array; B2: Float32Array;
}

export interface ModelParams {
  tokenEmb: Float32Array;    // [vocabSize, dModel]
  posEmb: Float32Array;      // [contextLength, dModel]
  layers: LayerParams[];
  lnfGamma: Float32Array;    // final layer norm
  lnfBeta: Float32Array;
  // output head shares token embedding (weight tying)
}

// ─── Gradient types (same structure as params) ───

export type LayerGrads = { [K in keyof LayerParams]: Float32Array };
export interface ModelGrads {
  tokenEmb: Float32Array;
  posEmb: Float32Array;
  layers: LayerGrads[];
  lnfGamma: Float32Array;
  lnfBeta: Float32Array;
}

// ─── Forward cache for backprop ───

interface AttentionCache {
  xNormed: Float32Array;
  ln1Cache: LayerNormCache;
  Q: Float32Array; K: Float32Array; V: Float32Array;
  attnWeights: Float32Array; // [nHeads, seqLen, seqLen]
  attnOut: Float32Array;     // [seqLen, dModel]
}

interface FFNCache {
  xNormed: Float32Array;
  ln2Cache: LayerNormCache;
  hidden: Float32Array;      // pre-gelu
  hiddenAct: Float32Array;   // post-gelu
  ffnOut: Float32Array;
}

interface LayerCache {
  inputX: Float32Array;
  attn: AttentionCache;
  afterAttn: Float32Array;
  ffn: FFNCache;
}

export interface ForwardResult {
  logits: Float32Array;    // [seqLen, vocabSize]
  layerCaches: LayerCache[];
  lnfCache: LayerNormCache;
  lnfOut: Float32Array;
  embedded: Float32Array;
  // For visualization
  allAttentionWeights: Float32Array[][]; // [layer][head] each [seqLen, seqLen]
}

// ─── Model ───

export class TransformerModel {
  config: TransformerConfig;
  params: ModelParams;
  grads!: ModelGrads;

  constructor(config: TransformerConfig) {
    this.config = config;
    this.params = this.initParams();
    this.grads = this.zeroGrads();
  }

  private initParams(): ModelParams {
    const { vocabSize, dModel, nLayers, nHeads, dFF, contextLength } = this.config;
    const layers: LayerParams[] = [];

    for (let l = 0; l < nLayers; l++) {
      layers.push({
        ln1Gamma: new Float32Array(dModel).fill(1),
        ln1Beta: zeros(dModel),
        Wq: randn(dModel * dModel, Math.sqrt(2 / (dModel + dModel / nHeads))),
        Wk: randn(dModel * dModel, Math.sqrt(2 / (dModel + dModel / nHeads))),
        Wv: randn(dModel * dModel, Math.sqrt(2 / (dModel + dModel / nHeads))),
        Bq: zeros(dModel), Bk: zeros(dModel), Bv: zeros(dModel),
        Wo: randn(dModel * dModel, Math.sqrt(2 / (dModel * 2))),
        Bo: zeros(dModel),
        ln2Gamma: new Float32Array(dModel).fill(1),
        ln2Beta: zeros(dModel),
        W1: randn(dModel * dFF, Math.sqrt(2 / dModel)),
        B1: zeros(dFF),
        W2: randn(dFF * dModel, Math.sqrt(2 / dFF)),
        B2: zeros(dModel),
      });
    }

    return {
      tokenEmb: randn(vocabSize * dModel),
      posEmb: randn(contextLength * dModel),
      layers,
      lnfGamma: new Float32Array(dModel).fill(1),
      lnfBeta: zeros(dModel),
    };
  }

  zeroGrads(): ModelGrads {
    const { vocabSize, dModel, nLayers, dFF, contextLength } = this.config;
    const layers: LayerGrads[] = [];
    for (let l = 0; l < nLayers; l++) {
      layers.push({
        ln1Gamma: zeros(dModel), ln1Beta: zeros(dModel),
        Wq: zeros(dModel * dModel), Wk: zeros(dModel * dModel),
        Wv: zeros(dModel * dModel),
        Bq: zeros(dModel), Bk: zeros(dModel), Bv: zeros(dModel),
        Wo: zeros(dModel * dModel), Bo: zeros(dModel),
        ln2Gamma: zeros(dModel), ln2Beta: zeros(dModel),
        W1: zeros(dModel * dFF), B1: zeros(dFF),
        W2: zeros(dFF * dModel), B2: zeros(dModel),
      });
    }
    return {
      tokenEmb: zeros(vocabSize * dModel),
      posEmb: zeros(contextLength * dModel),
      layers,
      lnfGamma: zeros(dModel),
      lnfBeta: zeros(dModel),
    };
  }

  clearGrads(): void {
    const g = this.grads;
    g.tokenEmb.fill(0);
    g.posEmb.fill(0);
    g.lnfGamma.fill(0);
    g.lnfBeta.fill(0);
    for (const lg of g.layers) {
      for (const key of Object.keys(lg) as (keyof LayerGrads)[]) {
        lg[key].fill(0);
      }
    }
  }

  countParams(): number {
    const { vocabSize, dModel, nLayers, dFF, contextLength } = this.config;
    let total = vocabSize * dModel + contextLength * dModel; // embeddings
    for (let l = 0; l < nLayers; l++) {
      total += dModel * 2; // ln1 gamma, beta
      total += dModel * dModel * 3 + dModel * 3; // Wq, Wk, Wv + biases
      total += dModel * dModel + dModel; // Wo + Bo
      total += dModel * 2; // ln2 gamma, beta
      total += dModel * dFF + dFF; // W1 + B1
      total += dFF * dModel + dModel; // W2 + B2
    }
    total += dModel * 2; // final LN
    // Output head reuses tokenEmb (weight tying), so no extra params
    return total;
  }

  /** Count params by category for display */
  countParamsBreakdown(): {
    embedding: number; attentionPerLayer: number;
    ffnPerLayer: number; layerNormPerLayer: number; outputHead: number; total: number;
  } {
    const { vocabSize, dModel, nLayers, dFF, contextLength } = this.config;
    const embedding = vocabSize * dModel + contextLength * dModel;
    const attentionPerLayer = dModel * dModel * 3 + dModel * 3 + dModel * dModel + dModel;
    const ffnPerLayer = dModel * dFF + dFF + dFF * dModel + dModel;
    const layerNormPerLayer = dModel * 4; // 2 layernorms * (gamma + beta)
    const outputHead = dModel * 2; // final LN only (weight tied)
    const total = embedding + nLayers * (attentionPerLayer + ffnPerLayer + layerNormPerLayer) + outputHead;
    return { embedding, attentionPerLayer, ffnPerLayer, layerNormPerLayer, outputHead, total };
  }

  // ─── Forward pass ───

  forward(tokenIds: Int32Array, seqLen: number): ForwardResult {
    const { dModel, nLayers, nHeads, vocabSize } = this.config;
    const headDim = dModel / nHeads;

    // 1. Embedding: token emb + positional emb
    const embedded = new Float32Array(seqLen * dModel);
    for (let t = 0; t < seqLen; t++) {
      const tokOff = tokenIds[t] * dModel;
      const posOff = t * dModel;
      const outOff = t * dModel;
      for (let d = 0; d < dModel; d++) {
        embedded[outOff + d] = this.params.tokenEmb[tokOff + d] + this.params.posEmb[posOff + d];
      }
    }

    let x = new Float32Array(embedded);
    const layerCaches: LayerCache[] = [];
    const allAttentionWeights: Float32Array[][] = [];

    // 2. Transformer layers
    for (let l = 0; l < nLayers; l++) {
      const lp = this.params.layers[l];
      const inputX = new Float32Array(x);

      // --- Self-Attention ---
      const ln1Cache: LayerNormCache = {
        mean: new Float32Array(seqLen),
        rstd: new Float32Array(seqLen),
        normalized: new Float32Array(seqLen * dModel),
      };
      const xNormed = layerNorm(x, lp.ln1Gamma, lp.ln1Beta, seqLen, dModel, undefined, ln1Cache);

      // Q, K, V projections
      const Q = matmul(xNormed, lp.Wq, seqLen, dModel, dModel);
      const K = matmul(xNormed, lp.Wk, seqLen, dModel, dModel);
      const V = matmul(xNormed, lp.Wv, seqLen, dModel, dModel);
      // Add biases
      for (let t = 0; t < seqLen; t++) {
        const off = t * dModel;
        for (let d = 0; d < dModel; d++) {
          Q[off + d] += lp.Bq[d];
          K[off + d] += lp.Bk[d];
          V[off + d] += lp.Bv[d];
        }
      }

      // Multi-head attention
      const attnWeights = new Float32Array(nHeads * seqLen * seqLen);
      const attnOut = new Float32Array(seqLen * dModel);
      const scale = 1 / Math.sqrt(headDim);
      const layerAttnWeights: Float32Array[] = [];

      for (let h = 0; h < nHeads; h++) {
        const headOff = h * headDim;
        const weightsOff = h * seqLen * seqLen;

        // Compute attention scores for this head
        for (let qi = 0; qi < seqLen; qi++) {
          for (let ki = 0; ki <= qi; ki++) { // causal: ki <= qi
            let score = 0;
            for (let d = 0; d < headDim; d++) {
              score += Q[qi * dModel + headOff + d] * K[ki * dModel + headOff + d];
            }
            attnWeights[weightsOff + qi * seqLen + ki] = score * scale;
          }
          // Causal mask: set future positions to -inf
          for (let ki = qi + 1; ki < seqLen; ki++) {
            attnWeights[weightsOff + qi * seqLen + ki] = -1e9;
          }
        }

        // Softmax per query position
        softmax(
          attnWeights.subarray(weightsOff, weightsOff + seqLen * seqLen),
          seqLen, seqLen
        );

        // Extract this head's attention weights for visualization
        layerAttnWeights.push(new Float32Array(
          attnWeights.subarray(weightsOff, weightsOff + seqLen * seqLen)
        ));

        // Weighted sum of V
        for (let qi = 0; qi < seqLen; qi++) {
          for (let d = 0; d < headDim; d++) {
            let sum = 0;
            for (let ki = 0; ki < seqLen; ki++) {
              sum += attnWeights[weightsOff + qi * seqLen + ki] * V[ki * dModel + headOff + d];
            }
            attnOut[qi * dModel + headOff + d] = sum;
          }
        }
      }

      allAttentionWeights.push(layerAttnWeights);

      // Output projection
      const projected = matmul(attnOut, lp.Wo, seqLen, dModel, dModel);
      for (let t = 0; t < seqLen; t++) {
        const off = t * dModel;
        for (let d = 0; d < dModel; d++) {
          projected[off + d] += lp.Bo[d];
        }
      }

      // Residual connection
      const afterAttn = new Float32Array(seqLen * dModel);
      for (let i = 0; i < afterAttn.length; i++) {
        afterAttn[i] = x[i] + projected[i];
      }

      // --- Feed-Forward Network ---
      const ln2Cache: LayerNormCache = {
        mean: new Float32Array(seqLen),
        rstd: new Float32Array(seqLen),
        normalized: new Float32Array(seqLen * dModel),
      };
      const x2Normed = layerNorm(afterAttn, lp.ln2Gamma, lp.ln2Beta, seqLen, dModel, undefined, ln2Cache);

      // FFN: Linear → GELU → Linear
      const hidden = matmul(x2Normed, lp.W1, seqLen, dModel, this.config.dFF);
      for (let t = 0; t < seqLen; t++) {
        const off = t * this.config.dFF;
        for (let d = 0; d < this.config.dFF; d++) {
          hidden[off + d] += lp.B1[d];
        }
      }
      const hiddenAct = gelu(hidden);
      const ffnOut = matmul(hiddenAct, lp.W2, seqLen, this.config.dFF, dModel);
      for (let t = 0; t < seqLen; t++) {
        const off = t * dModel;
        for (let d = 0; d < dModel; d++) {
          ffnOut[off + d] += lp.B2[d];
        }
      }

      // Residual connection
      x = new Float32Array(seqLen * dModel);
      for (let i = 0; i < x.length; i++) {
        x[i] = afterAttn[i] + ffnOut[i];
      }

      layerCaches.push({
        inputX,
        attn: { xNormed, ln1Cache, Q, K, V, attnWeights, attnOut },
        afterAttn,
        ffn: { xNormed: x2Normed, ln2Cache, hidden, hiddenAct, ffnOut },
      });
    }

    // 3. Final layer norm
    const lnfCache: LayerNormCache = {
      mean: new Float32Array(seqLen),
      rstd: new Float32Array(seqLen),
      normalized: new Float32Array(seqLen * dModel),
    };
    const lnfOut = layerNorm(x, this.params.lnfGamma, this.params.lnfBeta, seqLen, dModel, undefined, lnfCache);

    // 4. Output logits (weight-tied with token embeddings)
    const logits = matmulTransB(lnfOut, this.params.tokenEmb, seqLen, dModel, vocabSize);

    return { logits, layerCaches, lnfCache, lnfOut, embedded, allAttentionWeights };
  }

  // ─── Backward pass ───

  backward(
    tokenIds: Int32Array, seqLen: number,
    fwd: ForwardResult, gradLogits: Float32Array
  ): void {
    const { dModel, nLayers, nHeads, vocabSize, dFF } = this.config;
    const headDim = dModel / nHeads;

    // Grad through output projection (weight-tied)
    // logits = lnfOut × tokenEmb^T
    // dL/d(lnfOut) = gradLogits × tokenEmb
    let gradX = matmul(gradLogits, this.params.tokenEmb, seqLen, vocabSize, dModel);
    // dL/d(tokenEmb) += gradLogits^T × lnfOut (from output head usage)
    const gradTokEmbOut = matmulTransA(gradLogits, fwd.lnfOut, vocabSize, seqLen, dModel);
    addInPlace(this.grads.tokenEmb, gradTokEmbOut);

    // Grad through final layer norm
    const gradPreLnf = new Float32Array(seqLen * dModel);
    layerNormBackward(
      gradX, this.params.lnfGamma, fwd.lnfCache,
      seqLen, dModel, gradPreLnf, this.grads.lnfGamma, this.grads.lnfBeta
    );
    gradX = gradPreLnf;

    // Backward through each layer in reverse
    for (let l = nLayers - 1; l >= 0; l--) {
      const lp = this.params.layers[l];
      const lg = this.grads.layers[l];
      const cache = fwd.layerCaches[l];

      // --- FFN backward ---
      // x = afterAttn + ffnOut → gradAfterAttn += gradX, gradFFNOut = gradX
      const gradFFNOut = new Float32Array(gradX);

      // ffnOut = hiddenAct × W2 + B2
      // dL/dB2
      for (let t = 0; t < seqLen; t++) {
        for (let d = 0; d < dModel; d++) {
          lg.B2[d] += gradFFNOut[t * dModel + d];
        }
      }
      // dL/dW2 = hiddenAct^T × gradFFNOut
      const gradW2 = matmulTransA(cache.ffn.hiddenAct, gradFFNOut, dFF, seqLen, dModel);
      addInPlace(lg.W2, gradW2);
      // dL/d(hiddenAct) = gradFFNOut × W2^T
      const gradHiddenAct = matmulTransB(gradFFNOut, lp.W2, seqLen, dModel, dFF);

      // GELU backward
      const gradHidden = geluBackward(cache.ffn.hidden, gradHiddenAct);

      // hidden = x2Normed × W1 + B1
      for (let t = 0; t < seqLen; t++) {
        for (let d = 0; d < dFF; d++) {
          lg.B1[d] += gradHidden[t * dFF + d];
        }
      }
      const gradW1 = matmulTransA(cache.ffn.xNormed, gradHidden, dModel, seqLen, dFF);
      addInPlace(lg.W1, gradW1);
      const gradX2Normed = matmulTransB(gradHidden, lp.W1, seqLen, dFF, dModel);

      // LN2 backward
      const gradPreLn2 = new Float32Array(seqLen * dModel);
      layerNormBackward(
        gradX2Normed, lp.ln2Gamma, cache.ffn.ln2Cache,
        seqLen, dModel, gradPreLn2, lg.ln2Gamma, lg.ln2Beta
      );

      // Residual: afterAttn = inputX + projected → gradAfterAttn
      const gradAfterAttn = new Float32Array(seqLen * dModel);
      for (let i = 0; i < gradAfterAttn.length; i++) {
        gradAfterAttn[i] = gradX[i] + gradPreLn2[i]; // from both residual paths
      }

      // --- Attention backward ---
      const gradProjected = new Float32Array(gradAfterAttn);

      // projected = attnOut × Wo + Bo
      for (let t = 0; t < seqLen; t++) {
        for (let d = 0; d < dModel; d++) {
          lg.Bo[d] += gradProjected[t * dModel + d];
        }
      }
      const gradWo = matmulTransA(cache.attn.attnOut, gradProjected, dModel, seqLen, dModel);
      addInPlace(lg.Wo, gradWo);
      const gradAttnOut = matmulTransB(gradProjected, lp.Wo, seqLen, dModel, dModel);

      // Multi-head attention backward
      const gradQ = new Float32Array(seqLen * dModel);
      const gradK = new Float32Array(seqLen * dModel);
      const gradV = new Float32Array(seqLen * dModel);
      const scale = 1 / Math.sqrt(headDim);

      for (let h = 0; h < nHeads; h++) {
        const headOff = h * headDim;
        const weightsOff = h * seqLen * seqLen;

        // Backward through weighted sum: attnOut[qi] = sum_ki attnWeights[qi,ki] * V[ki]
        const gradWeights = new Float32Array(seqLen * seqLen);
        for (let qi = 0; qi < seqLen; qi++) {
          for (let ki = 0; ki < seqLen; ki++) {
            let dotGrad = 0;
            for (let d = 0; d < headDim; d++) {
              const gao = gradAttnOut[qi * dModel + headOff + d];
              dotGrad += gao * cache.attn.V[ki * dModel + headOff + d];
              gradV[ki * dModel + headOff + d] += cache.attn.attnWeights[weightsOff + qi * seqLen + ki] * gao;
            }
            gradWeights[qi * seqLen + ki] = dotGrad;
          }
        }

        // Softmax backward
        const gradScores = softmaxBackward(
          cache.attn.attnWeights.subarray(weightsOff, weightsOff + seqLen * seqLen),
          gradWeights, seqLen, seqLen
        );

        // Backward through scores: score = Q[qi] · K[ki] * scale
        for (let qi = 0; qi < seqLen; qi++) {
          for (let ki = 0; ki <= qi; ki++) { // causal
            const gs = gradScores[qi * seqLen + ki] * scale;
            for (let d = 0; d < headDim; d++) {
              gradQ[qi * dModel + headOff + d] += gs * cache.attn.K[ki * dModel + headOff + d];
              gradK[ki * dModel + headOff + d] += gs * cache.attn.Q[qi * dModel + headOff + d];
            }
          }
        }
      }

      // Q = xNormed × Wq + Bq → backward
      for (let t = 0; t < seqLen; t++) {
        for (let d = 0; d < dModel; d++) {
          lg.Bq[d] += gradQ[t * dModel + d];
          lg.Bk[d] += gradK[t * dModel + d];
          lg.Bv[d] += gradV[t * dModel + d];
        }
      }
      const gradWq = matmulTransA(cache.attn.xNormed, gradQ, dModel, seqLen, dModel);
      addInPlace(lg.Wq, gradWq);
      const gradWk = matmulTransA(cache.attn.xNormed, gradK, dModel, seqLen, dModel);
      addInPlace(lg.Wk, gradWk);
      const gradWv = matmulTransA(cache.attn.xNormed, gradV, dModel, seqLen, dModel);
      addInPlace(lg.Wv, gradWv);

      // Grad to xNormed from Q, K, V
      const gradXNormed1 = matmulTransB(gradQ, lp.Wq, seqLen, dModel, dModel);
      const gradXNormed2 = matmulTransB(gradK, lp.Wk, seqLen, dModel, dModel);
      const gradXNormed3 = matmulTransB(gradV, lp.Wv, seqLen, dModel, dModel);
      const gradXNormed = new Float32Array(seqLen * dModel);
      for (let i = 0; i < gradXNormed.length; i++) {
        gradXNormed[i] = gradXNormed1[i] + gradXNormed2[i] + gradXNormed3[i];
      }

      // LN1 backward
      const gradPreLn1 = new Float32Array(seqLen * dModel);
      layerNormBackward(
        gradXNormed, lp.ln1Gamma, cache.attn.ln1Cache,
        seqLen, dModel, gradPreLn1, lg.ln1Gamma, lg.ln1Beta
      );

      // Residual: x = inputX → gradX = gradAfterAttn + gradPreLn1
      gradX = new Float32Array(seqLen * dModel);
      for (let i = 0; i < gradX.length; i++) {
        gradX[i] = gradAfterAttn[i] + gradPreLn1[i];
      }
    }

    // Grad through embeddings
    for (let t = 0; t < seqLen; t++) {
      const tokId = tokenIds[t];
      const tokOff = tokId * dModel;
      const posOff = t * dModel;
      const xOff = t * dModel;
      for (let d = 0; d < dModel; d++) {
        this.grads.tokenEmb[tokOff + d] += gradX[xOff + d];
        this.grads.posEmb[posOff + d] += gradX[xOff + d];
      }
    }
  }

  // ─── Training step ───

  trainStep(tokenIds: Int32Array, seqLen: number): {
    loss: number;
    attentionWeights: Float32Array[][];
  } {
    // Prepare input/target: input = tokens[0..seqLen-1], target = tokens[1..seqLen]
    const inputIds = tokenIds.subarray(0, seqLen);
    const targetIds = tokenIds.subarray(1, seqLen + 1);
    const inputLen = inputIds.length;

    this.clearGrads();

    const fwd = this.forward(inputIds, inputLen);
    const { loss, gradLogits } = crossEntropyLoss(
      fwd.logits, targetIds, inputLen, this.config.vocabSize
    );

    this.backward(inputIds, inputLen, fwd, gradLogits);

    return { loss, attentionWeights: fwd.allAttentionWeights };
  }

  // ─── Inference: generate ───

  generate(
    seedIds: Int32Array, maxLen: number,
    temperature = 0.8, topK = 10
  ): { ids: Int32Array; probs: Float32Array[] } {
    const { vocabSize, contextLength } = this.config;
    const generated = new Int32Array(maxLen);
    const allProbs: Float32Array[] = [];
    let current = new Int32Array(seedIds);

    for (let step = 0; step < maxLen; step++) {
      // Truncate to context length
      if (current.length > contextLength) {
        current = current.subarray(current.length - contextLength);
      }

      const fwd = this.forward(current, current.length);
      // Get logits for last position
      const lastLogits = new Float32Array(vocabSize);
      const lastOff = (current.length - 1) * vocabSize;
      for (let v = 0; v < vocabSize; v++) {
        lastLogits[v] = fwd.logits[lastOff + v] / Math.max(temperature, 1e-8);
      }

      // Top-K filtering
      if (topK > 0 && topK < vocabSize) {
        const sorted = Array.from(lastLogits).map((v, i) => ({ v, i }))
          .sort((a, b) => b.v - a.v);
        const threshold = sorted[topK - 1].v;
        for (let v = 0; v < vocabSize; v++) {
          if (lastLogits[v] < threshold) lastLogits[v] = -1e9;
        }
      }

      // Softmax
      let maxVal = -Infinity;
      for (let v = 0; v < vocabSize; v++) {
        if (lastLogits[v] > maxVal) maxVal = lastLogits[v];
      }
      let sum = 0;
      for (let v = 0; v < vocabSize; v++) {
        lastLogits[v] = Math.exp(lastLogits[v] - maxVal);
        sum += lastLogits[v];
      }
      for (let v = 0; v < vocabSize; v++) lastLogits[v] /= sum;

      allProbs.push(new Float32Array(lastLogits));

      // Sample
      const r = Math.random();
      let cumulative = 0;
      let sampled = 0;
      for (let v = 0; v < vocabSize; v++) {
        cumulative += lastLogits[v];
        if (r < cumulative) { sampled = v; break; }
      }
      generated[step] = sampled;

      // Append to current
      const next = new Int32Array(current.length + 1);
      next.set(current);
      next[current.length] = sampled;
      current = next;
    }

    return { ids: generated, probs: allProbs };
  }

  /** Get full weights snapshot for visualization */
  getWeightsSnapshot(): {
    tokenEmb: Float32Array;
    posEmb: Float32Array;
  } {
    return {
      tokenEmb: new Float32Array(this.params.tokenEmb),
      posEmb: new Float32Array(this.params.posEmb),
    };
  }

  /** Get all parameter arrays (for optimizer) */
  getAllParams(): Float32Array[] {
    const all: Float32Array[] = [
      this.params.tokenEmb, this.params.posEmb,
    ];
    for (const lp of this.params.layers) {
      all.push(
        lp.ln1Gamma, lp.ln1Beta,
        lp.Wq, lp.Wk, lp.Wv, lp.Bq, lp.Bk, lp.Bv,
        lp.Wo, lp.Bo,
        lp.ln2Gamma, lp.ln2Beta,
        lp.W1, lp.B1, lp.W2, lp.B2,
      );
    }
    all.push(this.params.lnfGamma, this.params.lnfBeta);
    return all;
  }

  getAllGrads(): Float32Array[] {
    const all: Float32Array[] = [
      this.grads.tokenEmb, this.grads.posEmb,
    ];
    for (const lg of this.grads.layers) {
      all.push(
        lg.ln1Gamma, lg.ln1Beta,
        lg.Wq, lg.Wk, lg.Wv, lg.Bq, lg.Bk, lg.Bv,
        lg.Wo, lg.Bo,
        lg.ln2Gamma, lg.ln2Beta,
        lg.W1, lg.B1, lg.W2, lg.B2,
      );
    }
    all.push(this.grads.lnfGamma, this.grads.lnfBeta);
    return all;
  }
}
