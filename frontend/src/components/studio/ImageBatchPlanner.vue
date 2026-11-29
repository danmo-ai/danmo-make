<template>
  <DqDialog v-model:open="visible" :title="$t('production.batchPlannerTitle')" width="680px">
    <div class="image-batch-planner">
      <DqInput v-model="title" size="sm" :placeholder="$t('production.batchTitlePlaceholder')" />
      <DqInput
        v-model="promptText"
        type="textarea"
        :rows="8"
        resize="vertical"
        :placeholder="$t('production.batchPromptsPlaceholder')"
      />
      <div class="image-batch-planner__controls">
        <label>
          <span>{{ $t('production.outputsPerPrompt') }}</span>
          <DqSelect v-model="n" size="sm">
            <DqOption v-for="count in 4" :key="count" :value="count" :label="`×${count}`" />
          </DqSelect>
        </label>
        <label>
          <span>{{ $t('production.seedPolicy') }}</span>
          <DqSelect v-model="seedPolicy" size="sm">
            <DqOption value="increment" :label="$t('production.seedIncrement')" />
            <DqOption value="fixed" :label="$t('production.seedFixed')" />
            <DqOption value="random" :label="$t('production.seedRandom')" />
          </DqSelect>
        </label>
        <label>
          <span>{{ $t('studio.seed') }}</span>
          <DqInput v-model="baseSeed" size="sm" :disabled="seedPolicy === 'random'" />
        </label>
      </div>
      <div class="image-batch-planner__summary" :class="{ 'is-error': Boolean(error) }">
        <strong>{{ $t('production.batchOutputSummary', { prompts: prompts.length, count: n, total: totalOutputs }) }}</strong>
        <span v-if="error">{{ error }}</span>
        <span v-else>{{ $t('production.batchLimit', { max: maxOutputs }) }}</span>
      </div>
      <ol v-if="preview && !error" class="image-batch-planner__preview">
        <li v-for="(entry, index) in preview.entries" :key="`${index}-${entry.prompt}`">
          <span>{{ entry.prompt }}</span>
          <code>{{ entry.seed == null ? $t('production.seedRandom') : entry.seed }} · ×{{ entry.n }}</code>
        </li>
      </ol>
      <div class="image-batch-planner__actions">
        <DqButton size="sm" @click="visible = false">{{ $t('common.cancel') }}</DqButton>
        <DqButton type="primary" size="sm" :disabled="!preview || Boolean(error) || submitting" @click="submit">
          {{ submitting ? $t('studio.submitting') : $t('production.submitBatch') }}
        </DqButton>
      </div>
    </div>
  </DqDialog>
</template>

<script setup lang="ts">
import { computed, ref, watch } from 'vue';
import { randomSeed } from '@/utils/seed';
import {
  buildImageBatchPreview,
  MAX_IMAGE_BATCH_OUTPUTS,
  normalizeBatchPrompts,
} from '@/utils/productionBatch';
import type { ImageSeedPolicy } from '@/types';

const props = defineProps<{
  open: boolean;
  initialPrompt: string;
  initialTitle?: string;
  initialCount?: number;
  initialSeed?: string;
  submitting?: boolean;
}>();
const emit = defineEmits<{
  (e: 'update:open', value: boolean): void;
  (e: 'submit', payload: { title: string; prompts: string[]; n: number; seedPolicy: ImageSeedPolicy; seed: number }): void;
}>();

const visible = computed({ get: () => props.open, set: (value) => emit('update:open', value) });
const title = ref('');
const promptText = ref('');
const n = ref(1);
const seedPolicy = ref<ImageSeedPolicy>('increment');
const baseSeed = ref(String(randomSeed()));
const maxOutputs = MAX_IMAGE_BATCH_OUTPUTS;
const prompts = computed(() => normalizeBatchPrompts(promptText.value));
const preview = computed(() => {
  try {
    return buildImageBatchPreview(promptText.value, n.value, Number(baseSeed.value || 0), seedPolicy.value);
  } catch {
    return null;
  }
});
const totalOutputs = computed(() => prompts.value.length * n.value);
const error = computed(() => {
  if (!prompts.value.length) return '';
  try {
    buildImageBatchPreview(promptText.value, n.value, Number(baseSeed.value || 0), seedPolicy.value);
    return '';
  } catch (reason) {
    return reason instanceof Error ? reason.message : String(reason);
  }
});

watch(() => props.open, (open) => {
  if (!open) return;
  title.value = props.initialTitle || '';
  promptText.value = props.initialPrompt || '';
  n.value = props.initialCount || 1;
  const initialSeed = String(props.initialSeed ?? '').trim();
  baseSeed.value = initialSeed && Number.isFinite(Number(initialSeed)) ? String(Number(initialSeed)) : String(randomSeed());
});

function submit() {
  if (!preview.value || error.value) return;
  emit('submit', {
    title: title.value.trim(),
    prompts: preview.value.prompts,
    n: n.value,
    seedPolicy: seedPolicy.value,
    seed: Number(baseSeed.value || 0),
  });
}
</script>

<style scoped>
.image-batch-planner { display: flex; flex-direction: column; gap: 12px; }
.image-batch-planner__controls { display: grid; grid-template-columns: 140px 1fr 1fr; gap: 10px; }
.image-batch-planner__controls label { display: flex; flex-direction: column; gap: 5px; color: var(--dq-label-secondary); font-size: var(--dq-font-size-caption); }
.image-batch-planner__summary { display: flex; justify-content: space-between; gap: 12px; padding: 10px 12px; border-radius: var(--dq-radius-control); color: var(--dq-label-secondary); background: var(--dq-surface-inset); font-size: var(--dq-font-size-caption); }
.image-batch-planner__summary strong { color: var(--dq-label-primary); }
.image-batch-planner__summary.is-error { color: var(--dq-danger); }
.image-batch-planner__preview { display: flex; flex-direction: column; gap: 5px; max-height: 220px; margin: 0; padding: 0; overflow: auto; list-style: none; counter-reset: batch; }
.image-batch-planner__preview li { display: flex; gap: 12px; align-items: center; padding: 7px 10px; border: 1px solid var(--dq-border-subtle); border-radius: var(--dq-radius-control-sm); }
.image-batch-planner__preview li::before { counter-increment: batch; content: counter(batch); color: var(--dq-label-tertiary); }
.image-batch-planner__preview li > span { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.image-batch-planner__preview code { flex-shrink: 0; color: var(--dq-label-secondary); }
.image-batch-planner__actions { display: flex; justify-content: flex-end; gap: 8px; }
@media (max-width: 640px) { .image-batch-planner__controls { grid-template-columns: 1fr; } }
</style>
