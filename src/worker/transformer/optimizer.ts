/** AdamW optimizer with weight decay */
export class AdamW {
  private m: Float32Array[];
  private v: Float32Array[];
  private t = 0;
  private lr: number;
  private beta1: number;
  private beta2: number;
  private eps: number;
  private weightDecay: number;

  constructor(
    params: Float32Array[],
    lr = 3e-4,
    beta1 = 0.9,
    beta2 = 0.999,
    eps = 1e-8,
    weightDecay = 0.01
  ) {
    this.lr = lr;
    this.beta1 = beta1;
    this.beta2 = beta2;
    this.eps = eps;
    this.weightDecay = weightDecay;

    this.m = params.map(p => new Float32Array(p.length));
    this.v = params.map(p => new Float32Array(p.length));
  }

  step(params: Float32Array[], grads: Float32Array[], lr?: number): void {
    this.t++;
    const useLr = lr ?? this.lr;
    const bc1 = 1 - Math.pow(this.beta1, this.t);
    const bc2 = 1 - Math.pow(this.beta2, this.t);

    for (let i = 0; i < params.length; i++) {
      const p = params[i];
      const g = grads[i];
      const mi = this.m[i];
      const vi = this.v[i];

      for (let j = 0; j < p.length; j++) {
        // Update biased first and second moments
        mi[j] = this.beta1 * mi[j] + (1 - this.beta1) * g[j];
        vi[j] = this.beta2 * vi[j] + (1 - this.beta2) * g[j] * g[j];

        // Bias correction
        const mHat = mi[j] / bc1;
        const vHat = vi[j] / bc2;

        // AdamW: weight decay applied to param directly (not through gradient)
        p[j] -= useLr * (mHat / (Math.sqrt(vHat) + this.eps) + this.weightDecay * p[j]);
      }
    }
  }

  getStep(): number {
    return this.t;
  }
}

/** Learning rate schedule: linear warmup + cosine decay */
export function lrSchedule(
  step: number, warmupSteps: number, totalSteps: number, baseLr: number, minLr = 1e-5
): number {
  if (step < warmupSteps) {
    return baseLr * (step + 1) / warmupSteps;
  }
  const progress = (step - warmupSteps) / Math.max(1, totalSteps - warmupSteps);
  const cosine = 0.5 * (1 + Math.cos(Math.PI * progress));
  return minLr + (baseLr - minLr) * cosine;
}
