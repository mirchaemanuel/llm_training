import { useCallback, useEffect, useRef, useState } from 'react';

export interface Sonification {
  enabled: boolean;
  toggle: () => void;
  playLossTone: (loss: number) => void;
  playTokenTone: (prob: number) => void;
}

export function useSonification(): Sonification {
  const [enabled, setEnabled] = useState(false);
  const ctxRef = useRef<AudioContext | null>(null);

  // Lazily create AudioContext on first enable
  const getContext = useCallback((): AudioContext | null => {
    if (ctxRef.current) return ctxRef.current;
    try {
      ctxRef.current = new AudioContext();
      return ctxRef.current;
    } catch {
      return null;
    }
  }, []);

  const toggle = useCallback(() => {
    setEnabled((prev) => {
      const next = !prev;
      if (next) {
        // Create context on first toggle-on
        const ctx = getContext();
        if (ctx && ctx.state === 'suspended') {
          ctx.resume();
        }
      }
      return next;
    });
  }, [getContext]);

  // Map loss (0-5) to frequency (200-800 Hz). Higher loss = higher pitch.
  const playLossTone = useCallback(
    (loss: number) => {
      if (!enabled) return;
      const ctx = ctxRef.current;
      if (!ctx || ctx.state !== 'running') return;

      const t = Math.min(1, Math.max(0, loss / 5));
      const freq = 200 + t * 600; // 200 Hz (low loss) to 800 Hz (high loss)
      const now = ctx.currentTime;

      const osc = ctx.createOscillator();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(freq, now);

      const gain = ctx.createGain();
      gain.gain.setValueAtTime(0.1, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.05);

      osc.connect(gain);
      gain.connect(ctx.destination);

      osc.start(now);
      osc.stop(now + 0.05);
    },
    [enabled],
  );

  // Map probability (0-1) to tone. High prob = clear higher pitch, low prob = dull low pitch.
  const playTokenTone = useCallback(
    (prob: number) => {
      if (!enabled) return;
      const ctx = ctxRef.current;
      if (!ctx || ctx.state !== 'running') return;

      const t = Math.min(1, Math.max(0, prob));
      const freq = 150 + t * 500; // 150 Hz (low prob) to 650 Hz (high prob)
      const now = ctx.currentTime;

      const osc = ctx.createOscillator();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(freq, now);

      const gain = ctx.createGain();
      gain.gain.setValueAtTime(0.08, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.08);

      osc.connect(gain);
      gain.connect(ctx.destination);

      osc.start(now);
      osc.stop(now + 0.08);
    },
    [enabled],
  );

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (ctxRef.current) {
        ctxRef.current.close();
        ctxRef.current = null;
      }
    };
  }, []);

  return { enabled, toggle, playLossTone, playTokenTone };
}
