export class WordTokenizer {
  tokenToId: Map<string, number> = new Map();
  idToToken: string[] = [];
  vocabSize = 0;

  constructor(corpus: string) {
    const words = corpus.match(/\S+|\n/g) || [];
    const unique = [...new Set(words)].sort();
    for (const w of unique) {
      this.tokenToId.set(w, this.vocabSize);
      this.idToToken.push(w);
      this.vocabSize++;
    }
  }

  encode(text: string): Int32Array {
    const words = text.match(/\S+|\n/g) || [];
    const ids = new Int32Array(words.length);
    for (let i = 0; i < words.length; i++) {
      ids[i] = this.tokenToId.get(words[i]) ?? 0;
    }
    return ids;
  }

  /** Split text and return both tokens and IDs */
  tokenize(text: string): { token: string; id: number }[] {
    const words = text.match(/\S+|\n/g) || [];
    return words.map(w => ({ token: w, id: this.tokenToId.get(w) ?? -1 }));
  }

  decode(ids: Int32Array | number[]): string {
    const parts: string[] = [];
    for (let i = 0; i < ids.length; i++) {
      parts.push(this.idToToken[ids[i]] ?? '?');
    }
    let result = '';
    for (let i = 0; i < parts.length; i++) {
      if (parts[i] === '\n') {
        result += '\n';
      } else {
        if (i > 0 && parts[i - 1] !== '\n') result += ' ';
        result += parts[i];
      }
    }
    return result;
  }

  serialize(): { tokenToId: Record<string, number>; idToToken: string[] } {
    const obj: Record<string, number> = {};
    this.tokenToId.forEach((v, k) => { obj[k] = v; });
    return { tokenToId: obj, idToToken: [...this.idToToken] };
  }
}
