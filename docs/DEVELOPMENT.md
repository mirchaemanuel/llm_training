# μTransformer — Documentazione di Sviluppo

## Stack tecnologico

| Tecnologia | Versione | Scopo |
|------------|----------|-------|
| React | 19.2 | UI framework |
| Vite | 7.3 | Build tool + dev server |
| TypeScript | 5.9 | Type safety |
| Tailwind CSS | 4.2 | Styling (v4 con `@tailwindcss/vite` plugin) |
| Three.js | 0.183 | Rendering 3D |
| @react-three/fiber | 9.5 | React binding per Three.js |
| @react-three/drei | 10.7 | Helpers per Three.js (OrbitControls, Text, Grid) |
| @react-three/postprocessing | 3.0 | Effetti post-processing (Bloom) |

**Nessuna libreria ML**: tutta la matematica del transformer è implementata a mano con `Float32Array`.

---

## Architettura

```
┌─────────────────────────────────────────────────┐
│                   Browser                        │
│                                                  │
│  ┌──────────────┐     ┌───────────────────────┐ │
│  │  Main Thread  │◄───►│     Web Worker        │ │
│  │              │ msg  │                       │ │
│  │  React App   │     │  Transformer Engine   │ │
│  │  + Three.js  │     │  (math → model →      │ │
│  │              │     │   optimizer)           │ │
│  └──────────────┘     └───────────────────────┘ │
└─────────────────────────────────────────────────┘
```

### Principio fondamentale

Il training avviene in un **Web Worker** separato per non bloccare il main thread (UI).
La comunicazione avviene tramite `postMessage` con tipi TypeScript rigorosi.

---

## Struttura dei file

```
src/
├── main.tsx                          # Entry point React
├── App.tsx                           # Root component, tab routing, integrazione features
├── index.css                         # Stili globali, animazioni CSS, tutorial highlight
│
├── worker/
│   ├── training.worker.ts            # Web Worker: orchestrazione training/generazione
│   └── transformer/
│       ├── math.ts                   # Operazioni matematiche pure (Float32Array)
│       ├── model.ts                  # TransformerModel: forward, backward, generate
│       ├── tokenizer.ts             # WordTokenizer: encode/decode a livello di parola
│       └── optimizer.ts             # AdamW + cosine LR schedule
│
├── hooks/
│   ├── useTraining.ts               # Hook React: stato training, comunicazione worker
│   └── useTutorial.ts              # Hook React: stato tutorial guidato
│
├── components/
│   ├── ControlPanel.tsx             # Sidebar: config, bottoni, generazione rapida
│   ├── PipelineView.tsx             # Pipeline 5-step con typewriter + branching
│   ├── TokenDisplay.tsx             # Visualizzazione tokenizzazione
│   ├── EmbeddingViz.tsx             # Embedding 3D (statico, post-training)
│   ├── TrainingParticles.tsx        # Embedding 3D (live, durante training)
│   ├── AttentionHeatmap.tsx         # Heatmap attenzione 2D (Canvas)
│   ├── AttentionArcs.tsx            # Archi attenzione 3D (Three.js)
│   ├── TransformerFlow.tsx          # Diagramma architettura 3D
│   ├── ProbabilityBars.tsx          # Barre distribuzione probabilità
│   ├── GenerationView.tsx           # Vista generazione con confidenza
│   ├── LossChart.tsx                # Grafico loss nel pannello laterale
│   └── TutorialOverlay.tsx          # Overlay tutorial guidato
│
├── data/
│   ├── corpus.ts                    # Corpus italiano (~25 frasi)
│   └── tutorial.ts                  # Step del tutorial (12 step)
│
└── utils/
    ├── colors.ts                    # Palette colori, tokenColor, heatmapColor
    └── pca.ts                       # PCA via power iteration (d-dim → 3D)
```

---

## Motore Transformer (worker/transformer/)

### math.ts — Operazioni matematiche

Tutte le operazioni lavorano su `Float32Array` per performance. Ogni funzione ha la sua backward pass per il backpropagation.

| Funzione | Descrizione |
|----------|-------------|
| `matmul(A, B, M, K, N)` | Moltiplicazione matriciale A[M,K] × B[K,N] |
| `matmulTransA(A, B, M, K, N)` | Aᵀ[K,M] × B[K,N] |
| `matmulTransB(A, B, M, K, N)` | A[M,K] × Bᵀ[N,K] |
| `gelu(x)` / `geluBackward(x, gradOut)` | Attivazione GELU |
| `softmax(x, rows, cols)` | Softmax per riga (in-place) |
| `softmaxBackward(...)` | Backward della softmax |
| `layerNorm(x, gamma, beta, ...)` | Layer normalization con cache |
| `layerNormBackward(...)` | Backward della layer norm |
| `crossEntropyLoss(logits, targets, ...)` | Loss + gradiente |
| `zeros(n)` / `randn(n)` / `kaimingUniform(n, fanIn)` | Inizializzazione |

### model.ts — TransformerModel

Decoder-only transformer con weight tying (output head condivide i pesi con token embedding).

**Architettura del modello:**

```
Input IDs → Token Embedding + Position Embedding
                    ↓
         ┌──── Layer 0 ────┐
         │  LayerNorm       │
         │  Multi-Head Attn │ ← maschera causale
         │  + Residual      │
         │  LayerNorm       │
         │  FFN (GELU)      │
         │  + Residual      │
         └─────────────────┘
                    ↓
         ┌──── Layer 1 ────┐
         │    (identico)    │
         └─────────────────┘
                    ↓
         Final LayerNorm
                    ↓
         Output Head (= Token Embedding ᵀ)  ← weight tying
                    ↓
         Logits [seqLen × vocabSize]
```

**Parametri del modello (config default):**

| Componente | Parametri |
|------------|-----------|
| Token Embedding | vocabSize × 32 |
| Position Embedding | 64 × 32 |
| Per layer: LN1 gamma+beta | 32 + 32 |
| Per layer: Wq, Wk, Wv + bias | 3 × (32×32 + 32) |
| Per layer: Wo + bias | 32×32 + 32 |
| Per layer: LN2 gamma+beta | 32 + 32 |
| Per layer: FFN W1+B1, W2+B2 | 32×64 + 64 + 64×32 + 32 |
| Final LayerNorm | 32 + 32 |
| Output Head | (condiviso con Token Embedding) |
| **Totale** | **~20K parametri** |

**Metodi chiave:**

```typescript
// Forward pass completo — restituisce logits, embedded, allAttentionWeights
forward(tokenIds: Int32Array, seqLen: number): ForwardResult

// Training step = forward + loss + backward
trainStep(batch: Int32Array, seqLen: number): { loss: number; attentionWeights: Float32Array[][] }

// Generazione autoregressiva (non-streaming, blocca il worker)
generate(seedIds: Int32Array, maxLen: number, temperature: number, topK: number): { ids: Int32Array; probs: Float32Array[] }

// Snapshot pesi per visualizzazione
getWeightsSnapshot(): { tokenEmb: Float32Array; posEmb: Float32Array }
```

### tokenizer.ts — WordTokenizer

Tokenizer a livello di parola (non carattere, nonostante il commento in MEMORY.md).

```typescript
// Costruzione: analizza il corpus, assegna ID univoci alle parole
new WordTokenizer(corpus: string)

// Encoding: testo → Int32Array di ID
encode(text: string): Int32Array

// Decoding: ID → testo
decode(ids: Int32Array): string

// Tokenizzazione con dettagli
tokenize(text: string): { token: string; id: number }[]

// Serializzazione per invio al main thread
serialize(): { tokenToId: Record<string, number>; idToToken: string[] }
```

La regex `\S+|\n` divide il testo in parole (non-spazi) e newline.

### optimizer.ts — AdamW

AdamW con weight decay decoupled + schedule cosine per il learning rate.

```typescript
// Costruttore: riceve tutti i parametri del modello come Float32Array[]
new AdamW(params, lr=3e-4, beta1=0.9, beta2=0.999, eps=1e-8, weightDecay=0.01)

// Step: aggiorna i parametri usando i gradienti
step(params: Float32Array[], grads: Float32Array[], lr?: number): void

// Schedule: warmup lineare + decay coseno
lrSchedule(step, warmupSteps, totalSteps, baseLr, minLr=1e-5): number
```

---

## Comunicazione Worker ↔ Main Thread

### Messaggi in ingresso (Main → Worker)

```typescript
type WorkerInMessage =
  | { cmd: 'init'; config: TrainingConfig }
  | { cmd: 'start' }
  | { cmd: 'stop' }
  | { cmd: 'generate'; seed: string; maxLen: number; temperature: number; topK: number }
  | { cmd: 'generateStreaming'; seed: string; maxLen: number; temperature: number; topK: number }
  | { cmd: 'forwardPassAt'; tokenIds: number[]; position: number }
  | { cmd: 'generateFromBranch'; seedIds: number[]; branchPosition: number; altTokenId: number; maxLen: number; temperature: number; topK: number }
  | { cmd: 'getProbs'; seed: string }
  | { cmd: 'forwardPass'; text: string }
  | { cmd: 'reset' };
```

### Messaggi in uscita (Worker → Main)

| Tipo | Quando | Dati principali |
|------|--------|-----------------|
| `initialized` | Dopo `init` | vocabSize, totalParams, paramsBreakdown, tokenizer serializzato |
| `step` | Ogni step di training | step, loss, lr, tokensPerSec, elapsed; ogni 3 step anche attentionWeights + tokenEmb |
| `stopped` | Dopo `stop` o fine training | step |
| `autoStopped` | Convergenza automatica | reason, step |
| `generated` | Dopo `generate` | text, probs[][], tokens[] |
| `generatedToken` | Per ogni token in streaming | StreamingToken: tokenId, tokenWord, topK[], sequenceSoFar |
| `generationDone` | Fine generazione streaming | totalTokens |
| `forwardPassResult` | Dopo `forwardPass` | tokens, embeddings, attentionWeights, outputProbs, seqLen |
| `forwardPassAtResult` | Dopo `forwardPassAt` | attentionWeights, probs (top 10), seqLen |
| `branchGeneratedToken` | Per ogni token di branch | StreamingToken (stesso formato) |
| `branchGenerationDone` | Fine branch | totalTokens |
| `probs` | Dopo `getProbs` | distribution: { token, prob }[] |
| `error` | Errori | message |

### Snapshot durante il training

Ogni 3 step (costante `SNAPSHOT_INTERVAL`), il worker invia anche:
- `attentionWeights`: pesi di attenzione per layer/head dell'ultimo batch
- `tokenEmb`: embedding correnti dei token (per EmbeddingViz/TrainingParticles)

---

## Hook React

### useTraining.ts

Gestisce tutta la comunicazione con il Web Worker.

**Stato esposto:**

```typescript
{
  // Stato base
  status: 'idle' | 'initialized' | 'training' | 'stopped' | 'converged',
  metrics: { step, loss, lr, tokensPerSec, elapsed } | null,
  lossHistory: number[],          // max 500 valori
  modelInfo: ModelInfo | null,     // vocabSize, totalParams, paramsBreakdown, tokenizer
  error: string | null,
  autoStopReason: string | null,

  // Dati visualizzazione
  attentionWeights: Float32Array[][] | null,
  tokenEmb: Float32Array | null,

  // Generazione classica
  generatedText: string,
  generatedProbs: number[][],
  generatedTokens: number[],
  probDistribution: { token: string; prob: number }[],
  forwardPassData: ForwardPassResult | null,

  // Feature 1: Streaming
  streamingTokens: StreamingToken[],   // token accumulati incrementalmente
  isGenerating: boolean,

  // Feature 2: Esplorazione interattiva
  inspectedAttention: ForwardPassAtResult | null,
  branchTokens: StreamingToken[],
  isBranching: boolean,
}
```

**Callback esposti:**

```typescript
init(config: TrainingConfig): void
start(): void
stop(): void
generate(seed, maxLen, temperature, topK): void
generateStreaming(seed, maxLen, temperature, topK): void    // F1
forwardPassAt(tokenIds: number[], position: number): void   // F2
generateFromBranch(seedIds, branchPos, altTokenId, maxLen, temperature, topK): void  // F2
getProbs(seed: string): void
runForwardPass(text: string): void
reset(): void
```

### useTutorial.ts

Gestisce lo stato del tutorial guidato.

```typescript
{
  active: boolean,
  stepIndex: number,
  currentStep: TutorialStep | null,
  totalSteps: number,    // 12
  start(): void,
  stop(): void,
  next(): void,
  prev(): void,
  goTo(index: number): void,
}
```

---

## Componenti

### App.tsx — Root Component

Responsabilità:
- Inizializza `useTraining()` e `useTutorial()`
- Routing delle tab (7 tab)
- Passa props ai componenti child
- Gestisce lo swap `EmbeddingViz` ↔ `TrainingParticles` in base a `status === 'training'`
- Gestisce le auto-azioni del tutorial (click su bottoni via `data-tutorial` selectors)
- Integra `TutorialOverlay`

### PipelineView.tsx — Pipeline Interattiva

Il componente più complesso. Gestisce i 5 step della pipeline.

**Props:**

```typescript
interface Props {
  forwardPassData: ForwardPassResult | null;
  onRun: (text: string) => void;
  onGenerateStreaming: (...) => void;          // F1
  onForwardPassAt: (tokenIds, position) => void; // F2
  onGenerateFromBranch: (...) => void;          // F2
  streamingTokens: StreamingToken[];            // F1
  isGenerating: boolean;                        // F1
  inspectedAttention: ForwardPassAtResult | null; // F2
  branchTokens: StreamingToken[];               // F2
  isBranching: boolean;                         // F2
  generatedText: string;
  generatedProbs: number[][];
  generatedTokens: number[];
  tokenizer: { tokenToId; idToToken } | null;
  modelReady: boolean;
  nLayers: number;
  nHeads: number;
}
```

**Sotto-componenti interni:**
- `StepCard` — Card visuale per ogni step
- `MiniHeatmap` — Heatmap attenzione inline (Canvas 2D)
- `MiniProbBar` — Barre probabilità per ultimo token streaming
- `AttentionInspector` — Popup che mostra heatmap + alternative quando si clicca un token

**Flusso di interazione (Step 5):**

```
Utente clicca "Analizza"
    → runForwardPass(text) + generateStreaming(text, 30, 0.3, 5)

Token appaiono uno alla volta (streamingTokens[])
    → animazione CSS fadeInUp per ogni span
    → cursore lampeggiante (.blinking-cursor)
    → MiniProbBar mostra topK dell'ultimo token

Utente clicca su una parola generata
    → forwardPassAt(sequenceSoFar, position)
    → AttentionInspector appare con heatmap + probs

Utente clicca su alternativa nel top-3 strip
    → generateFromBranch(seedIds, branchPos, altTokenId, 15, 0.3, 5)
    → Branch appare sotto in viola
```

### TrainingParticles.tsx — Particelle Live (F3)

Sostituisce EmbeddingViz durante il training.

**Caratteristiche:**
- Posizioni aggiornate via PCA sui token embedding (ogni 3 step)
- **Trails**: memorizza ultime 5 posizioni per token, disegna segmenti di linea sfumati
- **Dimensione punto variabile**: basata sulla velocità (quanto si è mosso dall'ultimo update)
- **BackgroundParticles**: 200 particelle fluttuanti con rotazione lenta
- **InfoOverlay**: testo 3D con step, loss, tok/s (posizionato in alto a sinistra nella scena)
- Lerp smoothing a 0.08 per animazione fluida
- Auto-rotate a 0.8 speed

### TutorialOverlay.tsx — Overlay Tutorial (F4)

Card flottante posizionata in basso a destra.

**Meccanismo di highlight:**
1. Quando lo step ha un `selector`, trova l'elemento DOM e aggiunge la classe `.tutorial-highlight`
2. La classe CSS applica `z-index: 100` + `box-shadow: 0 0 0 4px cyan`
3. Un backdrop semitrasparente (`.tutorial-backdrop`) copre il resto con `z-index: 99`
4. Al cambio step, rimuove la classe dal precedente elemento

**Auto-azioni:**
Il tutorial può eseguire azioni automatiche tramite `data-tutorial` selectors:
- `init`: click su `[data-tutorial="init-btn"]`
- `train`: click su `[data-tutorial="train-btn"]`
- `type`: imposta il valore dell'input pipeline via `Object.getOwnPropertyDescriptor`
- `analyze`: click su `[data-tutorial="analyze-btn"]`

---

## Utilities

### pca.ts — PCA via Power Iteration

Riduce dati d-dimensionali a 3D per visualizzazione.

```
Input:  Float32Array [n × d]
Output: number[][]   [n × 3]
```

Algoritmo:
1. Centra i dati (sottrai la media)
2. Calcola matrice di covarianza [d × d]
3. Trova i top-3 autovettori via power iteration (50 iterazioni) + deflation
4. Proietta i dati sui 3 componenti principali

### colors.ts — Sistema colori

**Palette:**

```
bg:         #06060c    (sfondo principale)
bgPanel:    #0d0d1a    (pannelli)
bgCard:     #111128    (card)
border:     #1a1a3a    (bordi)
cyan:       #40c8e0    (accento primario)
accent:     #4a8ade    (accento secondario)
green:      #40d89c    (alta confidenza)
yellow:     #e0d040    (media confidenza)
orange:     #e8a040    (bassa confidenza)
red:        #e05858    (molto bassa)
purple:     #9a6ae0    (branch, articoli)
```

**Funzioni di coloring dei token:**
- Articoli (il, lo, la...) → viola
- Preposizioni (di, a, da...) → arancione
- Congiunzioni (e, o, ma...) → giallo
- Tutto il resto → cyan

---

## Animazioni CSS

Definite in `src/index.css`:

| Classe/Keyframe | Scopo |
|-----------------|-------|
| `@keyframes fadeInUp` | Token streaming: fade in + slide up |
| `.streaming-token` | Applica fadeInUp con delay incrementale |
| `@keyframes blink` | Cursore lampeggiante |
| `.blinking-cursor` | Carattere ▌ che lampeggia |
| `@keyframes pulse-token` | Pulsazione con glow cyan |
| `.tutorial-highlight` | z-index 100 + box-shadow cyan |
| `.tutorial-backdrop` | Overlay semitrasparente z-index 99 |

---

## Flusso dati completo

```
1. Utente configura parametri nel ControlPanel
2. Click "Initialize"
   → worker: handleInit() → crea WordTokenizer + TransformerModel + AdamW
   → main: status='initialized', modelInfo popolato

3. Click "Train"
   → worker: handleStart() → loop di training
   → ogni step: postMessage({ type: 'step', loss, ... })
   → ogni 3 step: anche attentionWeights + tokenEmb
   → convergenza: postMessage({ type: 'autoStopped' })

4. Tab "Pipeline" → click "Analizza"
   → worker: handleForwardPass(text) + handleGenerateStreaming(seed, ...)
   → forwardPassResult arriva → PipelineView mostra Step 1-4
   → generatedToken arriva uno alla volta → Step 5 typewriter

5. Click su parola generata
   → worker: handleForwardPassAt(tokenIds, position)
   → forwardPassAtResult arriva → AttentionInspector popup

6. Click su alternativa nel top-3
   → worker: handleGenerateFromBranch(seedIds, pos, altId, ...)
   → branchGeneratedToken arriva uno alla volta → branch viola
```

---

## Comandi di sviluppo

```bash
# Installazione
npm install

# Dev server (con HMR)
npm run dev

# Build di produzione
npm run build

# Type check
npx tsc --noEmit

# Lint
npm run lint

# Preview build di produzione
npm run preview
```

---

## Convenzioni

- **Nessuna libreria ML**: tutta la matematica è implementata a mano per scopo educativo
- **Float32Array ovunque** nel transformer engine per performance
- **Web Worker** per il training: non blocca mai il main thread
- **Comunicazione tipizzata**: `WorkerInMessage` e `WorkerOutMessage` con discriminated unions
- **Stili inline** con oggetto `COLORS` per coerenza del tema dark
- **Tailwind v4** per layout e utilities, non per colori (gestiti via COLORS)
- **Componenti 3D** con @react-three/fiber (React renderer per Three.js)
- **Nessun state management esterno**: tutto via hooks React + postMessage

---

## Estendere il progetto

### Aggiungere un nuovo comando al worker

1. Aggiungi il tipo in `WorkerInMessage` (training.worker.ts)
2. Aggiungi il tipo di risposta in `WorkerOutMessage`
3. Implementa la funzione handler nel worker
4. Aggiungi il `case` nel `switch` di `self.onmessage`
5. Aggiungi handler nel `switch` di `worker.onmessage` in useTraining.ts
6. Esponi il callback e lo stato nel return di `useTraining()`

### Aggiungere una nuova tab

1. Aggiungi l'entry in `TABS` in App.tsx
2. Aggiungi il tipo alla union `Tab`
3. Aggiungi il `{activeTab === 'newTab' && ...}` nel JSX
4. Crea il componente in `src/components/`

### Aggiungere uno step al tutorial

1. Aggiungi l'oggetto `TutorialStep` in `src/data/tutorial.ts`
2. Se serve un'azione automatica, aggiungi il `data-tutorial` attribute all'elemento target
3. Se serve una nuova azione, aggiungi il case in `handleTutorialAction` in App.tsx

### Modificare il corpus

Modifica `src/data/corpus.ts`. Il tokenizer si adatta automaticamente al vocabolario. Usa frasi con pattern ripetitivi (soggetto-verbo-complemento) per risultati migliori con un modello così piccolo.
