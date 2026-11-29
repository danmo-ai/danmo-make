const assert = {
  equal(actual: unknown, expected: unknown) {
    if (actual !== expected) throw new Error(`${String(actual)} !== ${String(expected)}`);
  },
  deepEqual(actual: unknown, expected: unknown) {
    if (JSON.stringify(actual) !== JSON.stringify(expected)) throw new Error('deep equality failed');
  },
};
import {
  buildImageGenerationRecipe,
  composerParamsFromRequest,
  validateImageRecipe,
} from './imageRecipe';

const recipe = buildImageGenerationRecipe({
  model: 'z-image-turbo',
  version: 'q4-mixed',
  params: {
    steps: 8,
    guidance: 2,
    width: 768,
    height: 1024,
    lora: 'style',
    controlnet: 'union',
    prompt: 'not a parameter',
    source_asset_id: 'do not persist',
  },
  prompt: 'a product',
  includePrompt: true,
  batchCount: 2,
});
assert.equal(recipe.schema_version, 1);
assert.equal(recipe.params.steps, 8);
assert.equal(recipe.params.prompt, undefined);
assert.equal(recipe.params.source_asset_id, undefined);
assert.equal(recipe.prompt, 'a product');
assert.deepEqual(validateImageRecipe(recipe, {
  modelVersions: ['z-image-turbo|q4-mixed'],
  loras: ['style'],
  controlNets: ['union'],
}), []);
assert.deepEqual(validateImageRecipe(recipe, {
  modelVersions: [],
  loras: [],
  controlNets: [],
}), ['z-image-turbo|q4-mixed', 'style', 'union']);

const restored = composerParamsFromRequest({
  size: '1280x720',
  source_fidelity: 0.25,
  adapters: [{ id: 'detail', weight: 0.65 }],
  structural_guide: { model_id: 'depth', weight: 0.9 },
});
assert.equal(restored.width, 1280);
assert.equal(restored.height, 720);
assert.equal(restored.strength, 0.75);
assert.equal(restored.lora, 'detail');
assert.equal(restored.lora_scale, 0.65);
assert.equal(restored.controlnet, 'depth');
assert.equal(restored.controlnet_strength, 0.9);

console.log('image recipe unit tests passed');
