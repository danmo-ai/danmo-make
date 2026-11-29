import type { ImageSeedPolicy } from '@/types';

export const MAX_IMAGE_BATCH_OUTPUTS = 100;

export interface ImageBatchPreviewEntry {
  prompt: string;
  seed: number | null;
  n: number;
}

export function normalizeBatchPrompts(text: string): string[] {
  return String(text || '')
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
}

export function seedForBatchEntry(baseSeed: number, index: number, policy: ImageSeedPolicy): number | null {
  if (!Number.isSafeInteger(baseSeed)) throw new Error('seed must be a safe integer');
  if (policy === 'random') return null;
  if (policy === 'fixed') return baseSeed;
  const seed = baseSeed + index;
  if (!Number.isSafeInteger(seed)) throw new Error('seed increment overflow');
  return seed;
}

export function buildImageBatchPreview(
  text: string,
  n: number,
  baseSeed: number,
  policy: ImageSeedPolicy,
): { prompts: string[]; entries: ImageBatchPreviewEntry[]; totalOutputs: number } {
  const prompts = normalizeBatchPrompts(text);
  if (!prompts.length) throw new Error('at least one prompt is required');
  if (!Number.isInteger(n) || n < 1) throw new Error('n must be at least 1');
  const totalOutputs = prompts.length * n;
  if (!Number.isSafeInteger(totalOutputs) || totalOutputs > MAX_IMAGE_BATCH_OUTPUTS) {
    throw new Error(`a batch cannot exceed ${MAX_IMAGE_BATCH_OUTPUTS} outputs`);
  }
  return {
    prompts,
    totalOutputs,
    entries: prompts.map((prompt, index) => ({
      prompt,
      n,
      seed: seedForBatchEntry(baseSeed, index, policy),
    })),
  };
}

export function aggregateBatchProgress(progressValues: number[]): number {
  if (!progressValues.length) return 0;
  return progressValues.reduce((sum, value) => sum + Math.max(0, Math.min(1, Number(value) || 0)), 0) / progressValues.length;
}
