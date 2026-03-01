import { useEffect, useRef } from 'react';
import { COLORS } from '../utils/colors';
import type { TutorialStep } from '../data/tutorial';

interface Props {
  active: boolean;
  step: TutorialStep | null;
  stepIndex: number;
  totalSteps: number;
  onNext: () => void;
  onPrev: () => void;
  onSkip: () => void;
  onAction: (action: TutorialStep['action']) => void;
}

export function TutorialOverlay({
  active, step, stepIndex, totalSteps,
  onNext, onPrev, onSkip, onAction,
}: Props) {
  const cardRef = useRef<HTMLDivElement>(null);
  const prevHighlightRef = useRef<Element | null>(null);

  // Apply highlight to the target element
  useEffect(() => {
    // Remove previous highlight
    if (prevHighlightRef.current) {
      prevHighlightRef.current.classList.remove('tutorial-highlight');
      prevHighlightRef.current = null;
    }

    if (!active || !step?.selector) return;

    const el = document.querySelector(step.selector);
    if (el) {
      el.classList.add('tutorial-highlight');
      prevHighlightRef.current = el;

      // Scroll element into view
      el.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }

    return () => {
      if (prevHighlightRef.current) {
        prevHighlightRef.current.classList.remove('tutorial-highlight');
        prevHighlightRef.current = null;
      }
    };
  }, [active, step]);

  // Execute auto-action when step changes
  useEffect(() => {
    if (!active || !step?.action || step.action === 'none') return;
    // Small delay to let the highlight appear first
    const timer = setTimeout(() => {
      onAction(step.action);
    }, 500);
    return () => clearTimeout(timer);
  }, [active, stepIndex]); // eslint-disable-line react-hooks/exhaustive-deps

  if (!active || !step) return null;

  return (
    <>
      {/* Backdrop */}
      <div className="tutorial-backdrop" onClick={onSkip} />

      {/* Card */}
      <div
        ref={cardRef}
        className="fixed z-[101] max-w-sm rounded-xl p-5 shadow-2xl"
        style={{
          background: COLORS.bgPanel,
          border: `1px solid ${COLORS.cyan}60`,
          boxShadow: `0 8px 32px rgba(64, 200, 224, 0.15)`,
          bottom: '24px',
          right: '24px',
        }}
      >
        {/* Progress dots */}
        <div className="flex gap-1 mb-3">
          {Array.from({ length: totalSteps }, (_, i) => (
            <div
              key={i}
              className="h-1 rounded-full transition-all duration-300"
              style={{
                width: i === stepIndex ? 16 : 6,
                background: i <= stepIndex ? COLORS.cyan : COLORS.border,
              }}
            />
          ))}
        </div>

        {/* Title */}
        <h3 className="text-sm font-bold mb-2" style={{ color: COLORS.cyan }}>
          {step.title}
        </h3>

        {/* Description */}
        <p className="text-xs leading-relaxed mb-4" style={{ color: COLORS.text }}>
          {step.description}
        </p>

        {/* Step counter */}
        <div className="text-[10px] mb-3" style={{ color: COLORS.textDim }}>
          {stepIndex + 1} / {totalSteps}
        </div>

        {/* Buttons */}
        <div className="flex items-center justify-between">
          <button
            onClick={onSkip}
            className="text-[11px] px-3 py-1.5 rounded"
            style={{ color: COLORS.textDim, background: COLORS.bg }}
          >
            Salta tutorial
          </button>

          <div className="flex gap-2">
            {stepIndex > 0 && (
              <button
                onClick={onPrev}
                className="text-[11px] px-3 py-1.5 rounded"
                style={{ color: COLORS.textDim, border: `1px solid ${COLORS.border}` }}
              >
                Indietro
              </button>
            )}
            <button
              onClick={onNext}
              className="text-[11px] px-4 py-1.5 rounded font-bold"
              style={{ background: COLORS.cyan, color: '#000' }}
            >
              {stepIndex >= totalSteps - 1 ? 'Fine' : 'Avanti'}
            </button>
          </div>
        </div>
      </div>
    </>
  );
}
