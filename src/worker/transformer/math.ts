// ─── Low-level math ops on Float32Array ───

/** Create a zero-filled Float32Array */
export function zeros(n: number): Float32Array {
  return new Float32Array(n);
}

/** Kaiming (He) uniform init */
export function kaimingUniform(n: number, fanIn: number): Float32Array {
  const limit = Math.sqrt(6 / fanIn);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = (Math.random() * 2 - 1) * limit;
  }
  return out;
}

/** Normal init */
export function randn(n: number, std = 0.02): Float32Array {
  const out = new Float32Array(n);
  for (let i = 0; i < n; i += 2) {
    const u1 = Math.random() || 1e-10;
    const u2 = Math.random();
    const r = Math.sqrt(-2 * Math.log(u1));
    out[i] = r * Math.cos(2 * Math.PI * u2) * std;
    if (i + 1 < n) out[i + 1] = r * Math.sin(2 * Math.PI * u2) * std;
  }
  return out;
}

// ─── Matrix operations ───

/** C = A × B, A is [M,K], B is [K,N], C is [M,N] */
export function matmul(
  A: Float32Array, B: Float32Array,
  M: number, K: number, N: number,
  C?: Float32Array
): Float32Array {
  if (!C) C = new Float32Array(M * N);
  for (let i = 0; i < M; i++) {
    const iK = i * K;
    const iN = i * N;
    for (let j = 0; j < N; j++) {
      let sum = 0;
      for (let k = 0; k < K; k++) {
        sum += A[iK + k] * B[k * N + j];
      }
      C[iN + j] = sum;
    }
  }
  return C;
}

/** C = Aᵀ × B, A is [K,M] (transposed to [M,K]), B is [K,N] */
export function matmulTransA(
  A: Float32Array, B: Float32Array,
  M: number, K: number, N: number,
  C?: Float32Array
): Float32Array {
  if (!C) C = new Float32Array(M * N);
  C.fill(0);
  for (let k = 0; k < K; k++) {
    const kM = k * M;
    const kN = k * N;
    for (let i = 0; i < M; i++) {
      const a = A[kM + i];
      const iN = i * N;
      for (let j = 0; j < N; j++) {
        C[iN + j] += a * B[kN + j];
      }
    }
  }
  return C;
}

/** C = A × Bᵀ, A is [M,K], B is [N,K] (transposed to [K,N]) */
export function matmulTransB(
  A: Float32Array, B: Float32Array,
  M: number, K: number, N: number,
  C?: Float32Array
): Float32Array {
  if (!C) C = new Float32Array(M * N);
  for (let i = 0; i < M; i++) {
    const iK = i * K;
    const iN = i * N;
    for (let j = 0; j < N; j++) {
      let sum = 0;
      const jK = j * K;
      for (let k = 0; k < K; k++) {
        sum += A[iK + k] * B[jK + k];
      }
      C[iN + j] = sum;
    }
  }
  return C;
}

// ─── Activation functions ───

/** GELU approximation: x * 0.5 * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3))) */
export function gelu(x: Float32Array, out?: Float32Array): Float32Array {
  const n = x.length;
  if (!out) out = new Float32Array(n);
  const c = Math.sqrt(2 / Math.PI);
  for (let i = 0; i < n; i++) {
    const v = x[i];
    const t = Math.tanh(c * (v + 0.044715 * v * v * v));
    out[i] = 0.5 * v * (1 + t);
  }
  return out;
}

/** Derivative of GELU w.r.t. input */
export function geluBackward(
  x: Float32Array, gradOut: Float32Array, gradIn?: Float32Array
): Float32Array {
  const n = x.length;
  if (!gradIn) gradIn = new Float32Array(n);
  const c = Math.sqrt(2 / Math.PI);
  for (let i = 0; i < n; i++) {
    const v = x[i];
    const u = c * (v + 0.044715 * v * v * v);
    const t = Math.tanh(u);
    const dtdu = 1 - t * t;
    const dudx = c * (1 + 3 * 0.044715 * v * v);
    // gelu(x) = 0.5 * x * (1 + tanh(u))
    // d(gelu)/dx = 0.5 * (1 + t) + 0.5 * x * dtdu * dudx
    gradIn[i] = gradOut[i] * (0.5 * (1 + t) + 0.5 * v * dtdu * dudx);
  }
  return gradIn;
}

// ─── Softmax ───

/** In-place softmax over rows of shape [rows, cols] */
export function softmax(x: Float32Array, rows: number, cols: number): void {
  for (let r = 0; r < rows; r++) {
    const off = r * cols;
    let max = -Infinity;
    for (let c = 0; c < cols; c++) {
      if (x[off + c] > max) max = x[off + c];
    }
    let sum = 0;
    for (let c = 0; c < cols; c++) {
      x[off + c] = Math.exp(x[off + c] - max);
      sum += x[off + c];
    }
    const invSum = 1 / sum;
    for (let c = 0; c < cols; c++) {
      x[off + c] *= invSum;
    }
  }
}

/** Softmax backward: dL/dx = softmax * (dL/dy - sum(dL/dy * y)) per row */
export function softmaxBackward(
  softmaxOut: Float32Array, gradOut: Float32Array,
  rows: number, cols: number, gradIn?: Float32Array
): Float32Array {
  if (!gradIn) gradIn = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    const off = r * cols;
    let dot = 0;
    for (let c = 0; c < cols; c++) {
      dot += softmaxOut[off + c] * gradOut[off + c];
    }
    for (let c = 0; c < cols; c++) {
      gradIn[off + c] = softmaxOut[off + c] * (gradOut[off + c] - dot);
    }
  }
  return gradIn;
}

// ─── Layer Normalization ───

export interface LayerNormCache {
  mean: Float32Array;
  rstd: Float32Array;
  normalized: Float32Array;
}

/** Layer norm over last dim: x is [rows, cols] */
export function layerNorm(
  x: Float32Array, gamma: Float32Array, beta: Float32Array,
  rows: number, cols: number, out?: Float32Array, cache?: LayerNormCache
): Float32Array {
  if (!out) out = new Float32Array(rows * cols);
  const eps = 1e-5;
  const mean = cache?.mean || new Float32Array(rows);
  const rstd = cache?.rstd || new Float32Array(rows);
  const normalized = cache?.normalized || new Float32Array(rows * cols);

  for (let r = 0; r < rows; r++) {
    const off = r * cols;
    let m = 0;
    for (let c = 0; c < cols; c++) m += x[off + c];
    m /= cols;
    mean[r] = m;

    let v = 0;
    for (let c = 0; c < cols; c++) {
      const d = x[off + c] - m;
      v += d * d;
    }
    v /= cols;
    const rs = 1 / Math.sqrt(v + eps);
    rstd[r] = rs;

    for (let c = 0; c < cols; c++) {
      const n = (x[off + c] - m) * rs;
      normalized[off + c] = n;
      out[off + c] = n * gamma[c] + beta[c];
    }
  }

  if (cache) {
    cache.mean = mean;
    cache.rstd = rstd;
    cache.normalized = normalized;
  }
  return out;
}

/** Layer norm backward */
export function layerNormBackward(
  gradOut: Float32Array,
  gamma: Float32Array,
  cache: LayerNormCache,
  rows: number, cols: number,
  gradIn: Float32Array,
  gradGamma: Float32Array,
  gradBeta: Float32Array
): void {
  const { normalized, rstd } = cache;

  for (let r = 0; r < rows; r++) {
    const off = r * cols;
    const rs = rstd[r];

    // Compute gradGamma and gradBeta contributions
    let dmean = 0;
    let dvar = 0;
    for (let c = 0; c < cols; c++) {
      const dy = gradOut[off + c];
      gradGamma[c] += dy * normalized[off + c];
      gradBeta[c] += dy;

      const dnorm = dy * gamma[c];
      dmean += dnorm;
      dvar += dnorm * normalized[off + c];
    }

    // gradIn
    const invN = 1 / cols;
    for (let c = 0; c < cols; c++) {
      const dnorm = gradOut[off + c] * gamma[c];
      gradIn[off + c] = rs * (dnorm - invN * (dmean + normalized[off + c] * dvar));
    }
  }
}

// ─── Utility ───

/** Elementwise add: a += b */
export function addInPlace(a: Float32Array, b: Float32Array): void {
  for (let i = 0; i < a.length; i++) a[i] += b[i];
}

/** Copy src into dst */
export function copy(dst: Float32Array, src: Float32Array): void {
  dst.set(src);
}

/** Cross-entropy loss for a batch of sequences */
export function crossEntropyLoss(
  logits: Float32Array, targets: Int32Array,
  batchLen: number, vocabSize: number
): { loss: number; gradLogits: Float32Array } {
  const gradLogits = new Float32Array(batchLen * vocabSize);

  // Apply softmax to logits (row-wise)
  const probs = new Float32Array(logits);
  softmax(probs, batchLen, vocabSize);

  let totalLoss = 0;
  for (let i = 0; i < batchLen; i++) {
    const off = i * vocabSize;
    const target = targets[i];
    const p = Math.max(probs[off + target], 1e-10);
    totalLoss -= Math.log(p);

    // Gradient: probs - one_hot(target)
    for (let v = 0; v < vocabSize; v++) {
      gradLogits[off + v] = probs[off + v];
    }
    gradLogits[off + target] -= 1;
  }

  // Average over batch
  const invB = 1 / batchLen;
  totalLoss *= invB;
  for (let i = 0; i < gradLogits.length; i++) gradLogits[i] *= invB;

  return { loss: totalLoss, gradLogits };
}
