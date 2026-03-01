import { useState, useCallback } from 'react';
import { TUTORIAL_STEPS, type TutorialStep } from '../data/tutorial';

export function useTutorial() {
  const [active, setActive] = useState(false);
  const [stepIndex, setStepIndex] = useState(0);

  const currentStep: TutorialStep | null = active ? TUTORIAL_STEPS[stepIndex] ?? null : null;
  const totalSteps = TUTORIAL_STEPS.length;

  const start = useCallback(() => {
    setStepIndex(0);
    setActive(true);
  }, []);

  const stop = useCallback(() => {
    setActive(false);
    setStepIndex(0);
    // Remove any lingering highlights
    document.querySelectorAll('.tutorial-highlight').forEach(el => {
      el.classList.remove('tutorial-highlight');
    });
  }, []);

  const next = useCallback(() => {
    setStepIndex(prev => {
      if (prev >= totalSteps - 1) {
        setActive(false);
        return 0;
      }
      return prev + 1;
    });
  }, [totalSteps]);

  const prev = useCallback(() => {
    setStepIndex(p => Math.max(0, p - 1));
  }, []);

  const goTo = useCallback((index: number) => {
    if (index >= 0 && index < totalSteps) {
      setStepIndex(index);
    }
  }, [totalSteps]);

  return {
    active,
    stepIndex,
    currentStep,
    totalSteps,
    start,
    stop,
    next,
    prev,
    goTo,
  };
}
