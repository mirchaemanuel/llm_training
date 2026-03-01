import { COLORS, tokenColor } from '../utils/colors';

interface Props {
  text: string;
  tokenizer: { tokenToId: Record<string, number>; idToToken: string[] } | null;
}

export function TokenDisplay({ text, tokenizer }: Props) {
  if (!tokenizer || !text) {
    return (
      <div className="p-4 text-center" style={{ color: COLORS.textDim }}>
        Initialize the model to see token visualization
      </div>
    );
  }

  const words = (text.match(/\S+|\n/g) || []).slice(0, 40);

  return (
    <div className="p-3">
      <div className="flex flex-wrap gap-1.5">
        {words.map((word, i) => {
          const id = tokenizer.tokenToId[word] ?? -1;
          const color = tokenColor(word);
          const display = word === '\n' ? '\u21B5' : word;

          return (
            <div
              key={i}
              className="flex flex-col items-center rounded px-2 py-1"
              style={{
                background: COLORS.bgCard,
                border: `1px solid ${COLORS.border}`,
                minWidth: '36px',
              }}
            >
              <span
                className="text-sm font-mono font-bold"
                style={{ color }}
              >
                {display}
              </span>
              <span
                className="text-[9px] font-mono mt-0.5"
                style={{ color: COLORS.textDim }}
              >
                {id}
              </span>
            </div>
          );
        })}
      </div>
      <p className="mt-2 text-xs" style={{ color: COLORS.textDim }}>
        Vocab size: {tokenizer.idToToken.length} words |
        Showing first {words.length} tokens
      </p>
    </div>
  );
}
