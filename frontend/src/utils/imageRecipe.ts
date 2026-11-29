import type { ImageGenerationRecipe, ImageSeedPolicy } from '@/types';

const RECIPE_PARAM_KEYS = [
  'negative_prompt',
  'use_pe',
  'steps',
  'guidance',
  'width',
  'height',
  'lora',
  'lora_scale',
  'seed',
  'strength',
  'controlnet',
  'controlnet_strength',
  'scheduler',
  'scheduler_shift',
  'use_empirical_mu',
  'prompt_mode',
  'lemica_mode',
  'teacache_mode',
  'latent_refine_scale',
  'latent_refine_denoise',
  'upscale_scale',
  'upscale_denoise',
  'upscale_tile',
] as const;

export function imageRecipeParams(params: Record<string, unknown>): Record<string, unknown> {
  const result: Record<string, unknown> = {};
  for (const key of RECIPE_PARAM_KEYS) {
    if (params[key] !== undefined) result[key] = params[key];
  }
  return result;
}

export function buildImageGenerationRecipe(input: {
  model: string;
  version?: string;
  params: Record<string, unknown>;
  title?: string;
  prompt?: string;
  includePrompt?: boolean;
  batchCount?: number;
  seedPolicy?: ImageSeedPolicy;
  action?: 'create' | 'upscale';
}): ImageGenerationRecipe {
  if (!input.model.trim()) throw new Error('recipe model is required');
  return {
    schema_version: 1,
    media: 'image',
    action: input.action || 'create',
    model: input.model,
    version: input.version || undefined,
    params: imageRecipeParams(input.params),
    title: input.title || undefined,
    prompt: input.includePrompt ? input.prompt || '' : undefined,
    batch_count: input.batchCount || 1,
    seed_policy: input.seedPolicy || 'increment',
  };
}

export function validateImageRecipe(
  recipe: ImageGenerationRecipe,
  available: {
    modelVersions: string[];
    loras?: string[];
    controlNets?: string[];
  },
): string[] {
  const missing: string[] = [];
  const modelVersion = `${recipe.model}|${recipe.version || ''}`;
  if (!available.modelVersions.includes(modelVersion)) missing.push(modelVersion);
  const lora = String(recipe.params.lora || '');
  if (lora && available.loras && !available.loras.includes(lora)) missing.push(lora);
  const controlNet = String(recipe.params.controlnet || '');
  if (controlNet && available.controlNets && !available.controlNets.includes(controlNet)) missing.push(controlNet);
  return missing;
}

export function composerParamsFromRequest(request: Record<string, unknown>): Record<string, unknown> {
  const params = imageRecipeParams(request);
  const size = String(request.size || '');
  const match = /^(\d+)x(\d+)$/i.exec(size);
  if (match) {
    params.width = Number(match[1]);
    params.height = Number(match[2]);
  }
  if (request.source_fidelity != null && Number.isFinite(Number(request.source_fidelity))) {
    params.strength = 1 - Number(request.source_fidelity);
  }
  const adapters = Array.isArray(request.adapters) ? request.adapters : [];
  if (adapters[0] && typeof adapters[0] === 'object') {
    const adapter = adapters[0] as Record<string, unknown>;
    params.lora = String(adapter.id || '');
    params.lora_scale = Number(adapter.weight ?? 0.8);
  }
  if (request.structural_guide && typeof request.structural_guide === 'object') {
    const guide = request.structural_guide as Record<string, unknown>;
    params.controlnet = String(guide.model_id || '');
    params.controlnet_strength = Number(guide.weight ?? 0.8);
  }
  return params;
}
