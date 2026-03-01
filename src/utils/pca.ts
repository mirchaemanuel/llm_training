/**
 * Simple PCA via power iteration to reduce d-dimensional data to 3D.
 * Input: data [n, d] as Float32Array
 * Returns: projected [n, 3] as number[][]
 */
export function pca3D(data: Float32Array, n: number, d: number): number[][] {
  if (n === 0 || d === 0) return [];

  // 1. Center the data
  const mean = new Float32Array(d);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) {
      mean[j] += data[i * d + j];
    }
  }
  for (let j = 0; j < d; j++) mean[j] /= n;

  const centered = new Float32Array(n * d);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) {
      centered[i * d + j] = data[i * d + j] - mean[j];
    }
  }

  // 2. Compute covariance matrix (d × d)
  const cov = new Float32Array(d * d);
  for (let i = 0; i < d; i++) {
    for (let j = i; j < d; j++) {
      let sum = 0;
      for (let k = 0; k < n; k++) {
        sum += centered[k * d + i] * centered[k * d + j];
      }
      sum /= Math.max(1, n - 1);
      cov[i * d + j] = sum;
      cov[j * d + i] = sum;
    }
  }

  // 3. Find top 3 eigenvectors via power iteration + deflation
  const components: Float32Array[] = [];
  const covWork = new Float32Array(cov);

  for (let comp = 0; comp < Math.min(3, d); comp++) {
    let vec = new Float32Array(d);
    // Random init
    for (let i = 0; i < d; i++) vec[i] = Math.random() - 0.5;

    // Power iteration (50 iterations is plenty for small d)
    for (let iter = 0; iter < 50; iter++) {
      const newVec = new Float32Array(d);
      for (let i = 0; i < d; i++) {
        let sum = 0;
        for (let j = 0; j < d; j++) {
          sum += covWork[i * d + j] * vec[j];
        }
        newVec[i] = sum;
      }

      // Normalize
      let norm = 0;
      for (let i = 0; i < d; i++) norm += newVec[i] * newVec[i];
      norm = Math.sqrt(norm) || 1;
      for (let i = 0; i < d; i++) newVec[i] /= norm;

      vec = newVec;
    }

    components.push(vec);

    // Deflate: remove this component from covariance matrix
    // eigenvalue
    let eigenvalue = 0;
    const Av = new Float32Array(d);
    for (let i = 0; i < d; i++) {
      let sum = 0;
      for (let j = 0; j < d; j++) sum += covWork[i * d + j] * vec[j];
      Av[i] = sum;
      eigenvalue += vec[i] * sum;
    }
    for (let i = 0; i < d; i++) {
      for (let j = 0; j < d; j++) {
        covWork[i * d + j] -= eigenvalue * vec[i] * vec[j];
      }
    }
  }

  // 4. Project data onto components
  const result: number[][] = [];
  for (let i = 0; i < n; i++) {
    const point: number[] = [];
    for (let c = 0; c < components.length; c++) {
      let dot = 0;
      for (let j = 0; j < d; j++) {
        dot += centered[i * d + j] * components[c][j];
      }
      point.push(dot);
    }
    // Pad to 3D if needed
    while (point.length < 3) point.push(0);
    result.push(point);
  }

  return result;
}
