# μTransformer — Guida Utente

## Cos'è μTransformer?

μTransformer è un'applicazione web interattiva che ti permette di costruire, addestrare e visualizzare un piccolo modello di linguaggio (LLM) direttamente nel tuo browser. Il modello impara da frasi in italiano e puoi osservare ogni passo del processo — dalla tokenizzazione alla generazione di testo.

Nessun server, nessuna GPU: tutto gira nel browser usando Web Workers.

---

## Come iniziare

### 1. Avvia l'applicazione

```bash
npm install
npm run dev
```

Apri il browser su `http://localhost:5173`.

### 2. Interfaccia principale

L'interfaccia è divisa in tre zone:

```
┌──────────────┬─────────────────────────────────┐
│              │  Tab bar (Pipeline, Tokens, ...) │
│  Pannello    ├─────────────────────────────────│
│  di          │                                 │
│  Controllo   │  Area di visualizzazione        │
│  (sidebar)   │                                 │
│              │                                 │
└──────────────┴─────────────────────────────────┘
```

- **Sidebar (sinistra)**: configurazione del modello, bottoni di controllo, generazione
- **Tab bar (in alto)**: 7 tab di visualizzazione
- **Area centrale**: contenuto della tab selezionata

---

## Pannello di Controllo

### Configurazione del modello

| Parametro | Default | Descrizione |
|-----------|---------|-------------|
| d_model | 32 | Dimensione dei vettori di embedding |
| n_layers | 2 | Numero di layer del transformer |
| n_heads | 2 | Numero di teste di attenzione per layer |
| d_ff | 64 | Dimensione del feed-forward network |
| Context Length | 64 | Lunghezza massima della sequenza |
| Learning Rate | 0.001 | Velocità di apprendimento |
| Total Steps | 3000 | Numero massimo di step di training |

### Bottoni di controllo

- **Initialize**: Crea il modello con i parametri configurati. I pesi vengono inizializzati casualmente.
- **Train**: Avvia il training. Il modello legge frasi dal corpus e impara a predire la parola successiva.
- **Stop**: Ferma il training manualmente.
- **Reset**: Cancella il modello e ricomincia da zero.

### Auto-stop

Il training si ferma automaticamente quando la loss converge (variazione < 0.0005 dopo 500 step). Tipicamente ci vogliono 800-1500 step.

### Generazione rapida

Nella sidebar puoi anche:
- Scrivere un testo seed
- Regolare temperatura (0 = deterministico, 1 = creativo) e lunghezza
- Generare testo con "Generate"
- Vedere la distribuzione di probabilità con "Get Probs"

---

## Le 7 Tab di visualizzazione

### 1. Pipeline Interattiva

La tab più importante. Mostra il flusso completo del transformer in 5 step:

**Come usarla:**
1. Scrivi una frase nel campo di testo (es. "il gatto dorme")
2. Premi "Analizza"
3. Usa i bottoni numerati (1-5) per navigare tra gli step, oppure premi "Auto-play"

**I 5 step:**

| Step | Cosa mostra |
|------|-------------|
| 1. Tokenizzazione | La frase divisa in parole, ciascuna con il suo ID numerico |
| 2. Embedding | Ogni token convertito in un vettore numerico (prime 8 dimensioni) |
| 3. Self-Attention | Heatmap che mostra quale parola "guarda" quale (per ogni layer e head) |
| 4. Predizione | Distribuzione di probabilità sulla prossima parola |
| 5. Generazione | Testo generato con effetto typewriter animato |

**Generazione animata (Step 5):**
- Le parole appaiono una alla volta con animazione
- Un cursore lampeggiante indica che la generazione è in corso
- I colori indicano la confidenza: verde (alta), giallo (media), arancione (bassa), rosso (molto bassa)
- Una mini-barra mostra la distribuzione dell'ultimo token generato

**Esplorazione interattiva (Step 5):**
- **Clicca su una parola generata** per vedere l'attention heatmap per quella posizione specifica
- **Nella striscia delle alternative**, clicca su un'alternativa (2a o 3a scelta) per creare un "branch": il modello genera una sequenza diversa partendo da quella scelta alternativa
- Il branch appare sotto la generazione originale, in colore viola

### 2. Tokenization

Mostra il corpus di training (25 frasi italiane) e come una frase di esempio viene tokenizzata. Ogni parola riceve un ID numerico univoco.

### 3. Embedding Space

Visualizzazione 3D degli embedding dei token tramite PCA. Ogni punto è una parola del vocabolario.

**Durante il training:**
- Si attiva la modalità "Training Particles" con:
  - Scie che mostrano il movimento delle parole
  - Particelle di sfondo per atmosfera
  - Overlay con step, loss e token/s in tempo reale
  - Le parole simili si raggruppano in cluster visibili

**Dopo il training:**
- Visualizzazione statica con rotazione automatica e label per ogni token

### 4. Attention

Due visualizzazioni affiancate:
- **Heatmap**: Matrice colorata che mostra i pesi di attenzione (più chiaro = più attenzione)
- **Arcs 3D**: Archi che collegano i token con linee proporzionali all'attenzione

### 5. Transformer Flow

Diagramma 3D dell'architettura del transformer: input → embedding → layer (attention + FFN) → output. Le connessioni residuali sono mostrate come linee tratteggiate arancioni.

### 6. Probabilities

Barre orizzontali che mostrano la distribuzione di probabilità sulla prossima parola, dato un input. Utile per capire quanto il modello è "sicuro" delle sue predizioni.

### 7. Generation

Vista dedicata alla generazione di testo con colori di confidenza e alternative per ogni posizione.

---

## Tutorial guidato

Premi il bottone **"Tutorial"** nella tab bar (in alto a destra) per un tour interattivo che spiega ogni concetto passo dopo passo.

Il tutorial:
- Ti guida attraverso 12 step
- Evidenzia l'elemento rilevante con un bordo cyan luminoso
- Può eseguire azioni automatiche (inizializzare il modello, avviare training, digitare testo)
- Cambia automaticamente tab quando necessario

Bottoni del tutorial:
- **Avanti**: prossimo step
- **Indietro**: step precedente
- **Salta tutorial**: chiudi il tutorial in qualsiasi momento

---

## Concetti chiave

### Tokenizzazione
Il testo viene diviso in parole (token). Ogni parola unica nel corpus riceve un ID numerico. Il modello non vede mai lettere — solo sequenze di numeri.

### Embedding
Ogni token ID viene convertito in un vettore di numeri reali (dimensione `d_model`). Questi vettori catturano il "significato" della parola in uno spazio geometrico.

### Self-Attention
Il meccanismo che permette ad ogni parola di "guardare" le parole precedenti per capire il contesto. La maschera causale impedisce di guardare il futuro.

### Generazione autoregressiva
Il modello genera testo una parola alla volta: predice la prossima parola, la aggiunge alla sequenza, e ripete. La temperatura controlla la casualità della scelta.

### Loss
L'errore del modello. Parte alto (il modello indovina a caso) e scende man mano che impara. Convergenza = il modello ha imparato il corpus.

---

## FAQ

**Q: Quanto tempo ci vuole per il training?**
Con i parametri default, il training converge in 3-10 secondi (800-1500 step).

**Q: Perché il testo generato si ripete?**
Il corpus è piccolo (25 frasi). Il modello impara pattern ripetitivi. È normale e dimostra che ha imparato il corpus.

**Q: Posso cambiare il corpus?**
Sì, modifica `src/data/corpus.ts`. Usa frasi con pattern ripetitivi per risultati migliori.

**Q: Funziona su mobile?**
L'app funziona su dispositivi moderni ma è ottimizzata per desktop. Le visualizzazioni 3D richiedono WebGL.

**Q: Serve una connessione internet?**
Solo per il primo caricamento. Dopo, tutto gira offline nel browser.
