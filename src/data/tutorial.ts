export interface TutorialStep {
  id: string;
  title: string;
  description: string;
  tab?: string;          // which tab to switch to
  pipelineStep?: number; // which pipeline step to highlight
  selector?: string;     // CSS selector for highlight element
  action?: 'init' | 'train' | 'type' | 'analyze' | 'none';
}

export const TUTORIAL_STEPS: TutorialStep[] = [
  {
    id: 'welcome',
    title: 'Benvenuto nel μTransformer!',
    description: 'Questo tutorial ti guiderà attraverso ogni fase di un transformer — dalla tokenizzazione alla generazione di testo. Imparerai come un modello di linguaggio funziona "dentro".',
    action: 'none',
  },
  {
    id: 'control-panel',
    title: 'Pannello di controllo',
    description: 'Qui a sinistra puoi configurare il modello: dimensione dell\'embedding, numero di layer, heads di attenzione. Questi iperparametri definiscono la capacità del modello.',
    selector: '[data-tutorial="control-panel"]',
    action: 'none',
  },
  {
    id: 'init',
    title: 'Inizializzazione del modello',
    description: 'Premi "Inizializza" per creare il modello. I pesi vengono inizializzati casualmente — il modello non sa ancora nulla!',
    selector: '[data-tutorial="init-btn"]',
    action: 'init',
  },
  {
    id: 'training',
    title: 'Training',
    description: 'Ora addestriamo il modello sul corpus italiano. Ad ogni step, il modello legge un frammento di testo e impara a predire la parola successiva. La loss (errore) diminuirà man mano che impara.',
    selector: '[data-tutorial="train-btn"]',
    action: 'train',
  },
  {
    id: 'embedding-tab',
    title: 'Spazio degli embedding',
    description: 'Durante il training, ogni parola diventa un punto nello spazio multidimensionale. Parole simili (articoli, verbi, nomi) si raggruppano in cluster. Guarda come si muovono in tempo reale!',
    tab: 'embedding',
    action: 'none',
  },
  {
    id: 'pipeline-tab',
    title: 'Pipeline Interattiva',
    description: 'Questa è la vista principale. Qui puoi seguire passo dopo passo come il transformer elabora una frase — dalla tokenizzazione alla generazione.',
    tab: 'pipeline',
    action: 'none',
  },
  {
    id: 'pipeline-input',
    title: 'Scrivi una frase',
    description: 'Digita una frase in italiano nel campo di testo. Il modello la analizzerà token per token.',
    tab: 'pipeline',
    selector: '[data-tutorial="pipeline-input"]',
    action: 'type',
  },
  {
    id: 'analyze',
    title: 'Analizza!',
    description: 'Premi "Analizza" per vedere come il transformer elabora la tua frase. Vedrai tokenizzazione, embedding, attenzione, probabilità e generazione — tutto in tempo reale.',
    tab: 'pipeline',
    selector: '[data-tutorial="analyze-btn"]',
    action: 'analyze',
  },
  {
    id: 'tokenization',
    title: 'Step 1: Tokenizzazione',
    description: 'Il testo viene diviso in parole (token). Ogni token riceve un ID numerico. Il modello non vede mai lettere — solo numeri!',
    tab: 'pipeline',
    pipelineStep: 1,
    action: 'none',
  },
  {
    id: 'attention',
    title: 'Step 3: Self-Attention',
    description: 'Ogni parola "guarda" le parole precedenti per capire il contesto. L\'attention heatmap mostra chi guarda chi: più chiaro = più attenzione. La maschera causale impedisce di guardare il futuro.',
    tab: 'pipeline',
    pipelineStep: 3,
    action: 'none',
  },
  {
    id: 'generation',
    title: 'Step 5: Generazione',
    description: 'Il modello genera testo una parola alla volta. Clicca su una parola generata per esplorare l\'attenzione, oppure clicca su un\'alternativa per vedere un "branch" diverso!',
    tab: 'pipeline',
    pipelineStep: 5,
    action: 'none',
  },
  {
    id: 'finish',
    title: 'Tutorial completato!',
    description: 'Ora sai come funziona un transformer dall\'interno. Esplora le altre tab (Attention, Flow, Probabilities) per approfondire. Buon divertimento!',
    action: 'none',
  },
];
