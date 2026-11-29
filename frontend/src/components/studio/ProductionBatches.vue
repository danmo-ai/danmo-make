<template>
  <div class="production-batches">
    <section class="production-batches__list">
      <div v-if="!batches.length && !loading" class="production-batches__empty">{{ $t('production.batchEmpty') }}</div>
      <button
        v-for="batch in batches"
        :key="batch.id"
        type="button"
        class="production-batches__row"
        :class="{ 'is-selected': batch.id === selectedId }"
        @click="selectBatch(batch.id)"
      >
        <span class="production-batches__row-top">
          <strong>{{ batch.title }}</strong>
          <DqTag size="sm" effect="plain">{{ batch.status }}</DqTag>
        </span>
        <span class="production-batches__model">{{ batch.models.join(', ') }}</span>
        <span class="production-batches__counts">
          {{ batch.counts.completed }}/{{ batch.task_count }} · {{ batch.asset_count ?? batch.counts.completed }}/{{ batch.total_outputs }}
        </span>
        <span class="production-batches__bar"><i :style="{ width: `${Math.round(batch.progress * 100)}%` }" /></span>
      </button>
    </section>

    <section v-if="selectedBatch" class="production-batches__detail">
      <header class="production-batches__detail-head">
        <div>
          <h3>{{ selectedBatch.title }}</h3>
          <p>{{ selectedBatch.id }} · {{ selectedBatch.models.join(', ') }}</p>
        </div>
        <div class="production-batches__actions">
          <DqButton v-if="selectedBatch.can_cancel" size="sm" :disabled="busy" @click="cancelBatch">{{ $t('production.batchCancel') }}</DqButton>
          <DqButton v-if="selectedBatch.can_retry" size="sm" :disabled="busy" @click="retryBatch">{{ $t('production.batchRetry') }}</DqButton>
          <DqButton size="sm" :disabled="busy || !resultItems.length" @click="exportBatch">{{ $t('production.batchExport') }}</DqButton>
        </div>
      </header>

      <div v-if="resultItems.length" class="production-batches__results">
        <div class="production-batches__result-tools">
          <strong>{{ $t('production.batchResults') }} {{ resultItems.length }}</strong>
          <DqButton size="sm" type="text" @click="favoritesOnly = !favoritesOnly">
            {{ $t('production.favoritesOnly') }} {{ favoritesOnly ? '✓' : '' }}
          </DqButton>
          <span>{{ selectedPaths.size }} / {{ visibleItems.length }}</span>
          <DqButton size="sm" :disabled="selectedItems.length < 2 || selectedItems.length > 4" @click="compareOpen = true">{{ $t('production.compare') }}</DqButton>
          <DqButton size="sm" :disabled="!selectedItems.length" @click="openUpscale">{{ $t('production.batchUpscale') }}</DqButton>
          <DqButton size="sm" :disabled="!selectedItems.length" @click="exportSelected">{{ $t('production.exportSelected') }}</DqButton>
        </div>
        <div class="production-batches__asset-grid">
          <article v-for="item in visibleItems" :key="item.path" :class="{ 'is-selected': selectedPaths.has(item.path) }">
            <button type="button" class="production-batches__asset-select" :aria-label="item.name" @click="toggleAsset(item.path)" />
            <img :src="item.thumbnail" :alt="item.name" loading="lazy" />
            <button type="button" class="production-batches__favorite" :label="$t('production.favorite')" @click="toggleFavorite(item)">
              {{ item.metadata?.favorite ? '★' : '☆' }}
            </button>
            <div><span>{{ item.prompt || item.name }}</span><code>seed {{ item.metadata?.seed ?? '—' }}</code></div>
          </article>
        </div>
      </div>

      <div class="production-batches__tasks">
        <h4>{{ $t('production.batchTasks') }}</h4>
        <button v-for="task in selectedBatch.tasks || []" :key="task.id" type="button" @click="emit('select-task', task.id)">
          <span>{{ (task.batch_index ?? 0) + 1 }}. {{ task.params?.prompt || task.kind }}</span>
          <code>{{ task.status }} · {{ Math.round((task.progress || 0) * 100) }}%</code>
        </button>
      </div>
    </section>
    <section v-else class="production-batches__detail production-batches__empty">{{ $t('production.batchEmpty') }}</section>

    <ImageCompareDialog v-model:open="compareOpen" :items="selectedItems" />

    <DqDialog v-model:open="upscaleOpen" :title="$t('production.batchUpscale')" width="460px">
      <div class="production-batches__upscale">
        <DqSelect v-model="upscaleModel" size="sm">
          <DqOption v-for="option in upscaleOptions" :key="option" :value="option" :label="option" />
        </DqSelect>
        <label>{{ $t('create.upscaleScale') }}<DqInput v-model.number="upscaleScale" type="number" :min="2" :max="4" :step="2" /></label>
        <label>{{ $t('create.upscaleDenoise') }}<DqInput v-model.number="upscaleDenoise" type="number" :min="0" :max="1" :step="0.05" /></label>
        <label>{{ $t('create.upscaleTile') }}<DqInput v-model.number="upscaleTile" type="number" :min="0" :step="64" /></label>
        <DqButton type="primary" :disabled="!upscaleModel || busy" @click="submitUpscale">{{ $t('production.batchUpscale') }} ×{{ selectedItems.length }}</DqButton>
      </div>
    </DqDialog>
  </div>
</template>

<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue';
import { useRoute, useRouter } from 'vue-router';
import { api, assetRowToGalleryItem } from '@/utils/api';
import { confirm, toast } from '@/utils/feedback';
import { $tt } from '@/utils/i18n';
import { downloadBlob } from '@/utils/canvasExport';
import ImageCompareDialog from '@/components/studio/ImageCompareDialog.vue';
import type { GalleryItem, ImageBatch } from '@/types';

const props = defineProps<{ initialBatchId?: string; refreshKey?: number }>();
const emit = defineEmits<{ (e: 'select-task', taskId: string): void }>();
const route = useRoute();
const router = useRouter();
const batches = ref<ImageBatch[]>([]);
const selectedBatch = ref<ImageBatch | null>(null);
const selectedId = ref(props.initialBatchId || '');
const loading = ref(false);
const busy = ref(false);
const selectedPaths = ref<Set<string>>(new Set());
const favoritesOnly = ref(false);
const compareOpen = ref(false);
const upscaleOpen = ref(false);
const upscaleOptions = ref<string[]>([]);
const upscaleModel = ref('');
const upscaleScale = ref(2);
const upscaleDenoise = ref(0.3);
const upscaleTile = ref(1024);
let timer: ReturnType<typeof setInterval> | null = null;

const resultItems = computed(() => (selectedBatch.value?.assets || []).map(assetRowToGalleryItem));
const visibleItems = computed(() => favoritesOnly.value ? resultItems.value.filter((item) => item.metadata?.favorite) : resultItems.value);
const selectedItems = computed(() => resultItems.value.filter((item) => selectedPaths.value.has(item.path)));

async function refresh(keepSelection = true) {
  if (loading.value) return;
  loading.value = true;
  try {
    batches.value = await api.gen.listImageBatches();
    if (!selectedId.value) selectedId.value = props.initialBatchId || batches.value[0]?.id || '';
    if (selectedId.value) {
      selectedBatch.value = await api.gen.getImageBatch(selectedId.value);
      if (!keepSelection) selectedPaths.value = new Set();
    } else {
      selectedBatch.value = null;
    }
  } catch (error) {
    toast.error($tt('studio.error', { msg: (error as Error).message }));
  } finally {
    loading.value = false;
  }
}

function selectBatch(id: string) {
  selectedId.value = id;
  selectedPaths.value = new Set();
  router.replace({ query: { ...route.query, batch: id, id: undefined } });
  void refresh();
}

watch(() => props.initialBatchId, (id) => {
  if (id && id !== selectedId.value) selectBatch(id);
});
watch(() => props.refreshKey, () => { void refresh(); });

function toggleAsset(path: string) {
  const next = new Set(selectedPaths.value);
  if (next.has(path)) next.delete(path); else next.add(path);
  selectedPaths.value = next;
}

async function toggleFavorite(item: GalleryItem) {
  const id = item.path.slice('asset:'.length);
  try {
    await api.gen.setAssetFavorite(id, !item.metadata?.favorite);
    await refresh();
  } catch (error) {
    toast.error($tt('studio.error', { msg: (error as Error).message }));
  }
}

async function cancelBatch() {
  if (!selectedBatch.value) return;
  try {
    await confirm($tt('production.batchCancel'), selectedBatch.value.title);
  } catch { return; }
  busy.value = true;
  try {
    await api.gen.cancelImageBatch(selectedBatch.value.id);
    toast.success($tt('production.batchCancelled'));
    await refresh();
  } catch (error) {
    toast.error($tt('studio.error', { msg: (error as Error).message }));
  } finally { busy.value = false; }
}

async function retryBatch() {
  if (!selectedBatch.value) return;
  busy.value = true;
  try {
    const batch = await api.gen.retryImageBatch(selectedBatch.value.id);
    selectedId.value = batch.id;
    selectedBatch.value = batch;
    selectedPaths.value = new Set();
    toast.success($tt('production.batchRetried'));
    await refresh(false);
  } catch (error) {
    toast.error($tt('studio.error', { msg: (error as Error).message }));
  } finally { busy.value = false; }
}

async function download(options: { assetIds?: string[]; batchId?: string }, name: string) {
  busy.value = true;
  try {
    const blob = await api.gen.exportAssets(options);
    downloadBlob(blob, `${name.replace(/[^\w\u4e00-\u9fff-]+/g, '_')}.zip`);
    toast.success($tt('production.exportReady'));
  } catch (error) {
    toast.error($tt('studio.error', { msg: (error as Error).message }));
  } finally { busy.value = false; }
}

async function exportBatch() {
  if (selectedBatch.value) await download({ batchId: selectedBatch.value.id }, selectedBatch.value.title);
}
async function exportSelected() {
  await download({ assetIds: selectedItems.value.map((item) => item.path.slice('asset:'.length)) }, selectedBatch.value?.title || 'selection');
}

async function openUpscale() {
  if (!selectedItems.value.length) return;
  try {
    const [registry, detailed] = await Promise.all([api.registry.getFull(), api.settings.getModelsDetailedStatus()]);
    const options: string[] = [];
    for (const [model, row] of Object.entries(registry.models || {})) {
      const config = row as Record<string, unknown>;
      if (!config.actions || !(config.actions as Record<string, unknown>).upscale) continue;
      const versions = (config.versions || {}) as Record<string, unknown>;
      const status = ((detailed as Record<string, any>)[model]?.versions || {}) as Record<string, { ready?: boolean }>;
      for (const version of Object.keys(versions)) {
        if (status[version]?.ready) options.push(`${model}|${version}`);
      }
    }
    upscaleOptions.value = options;
    upscaleModel.value = options[0] || '';
    upscaleOpen.value = true;
  } catch (error) {
    toast.error($tt('studio.error', { msg: (error as Error).message }));
  }
}

async function submitUpscale() {
  const [model, version] = upscaleModel.value.split('|');
  if (!model) return;
  busy.value = true;
  try {
    const batch = await api.gen.createImageBatch({
      title: `${selectedBatch.value?.title || 'Images'} · upscale`,
      operation: 'upscale',
      source_asset_ids: selectedItems.value.map((item) => item.path.slice('asset:'.length)),
      base_request: {
        model: version ? `${model}:${version}` : model,
        scale: upscaleScale.value,
        denoise: upscaleDenoise.value,
        tile_size: upscaleTile.value,
      },
    });
    upscaleOpen.value = false;
    selectedId.value = batch.id;
    selectedBatch.value = batch;
    selectedPaths.value = new Set();
    await refresh(false);
  } catch (error) {
    toast.error($tt('studio.error', { msg: (error as Error).message }));
  } finally { busy.value = false; }
}

onMounted(() => {
  void refresh(false);
  timer = setInterval(() => {
    if (selectedBatch.value?.can_cancel) void refresh();
  }, 1500);
});
onBeforeUnmount(() => { if (timer) clearInterval(timer); });
</script>

<style scoped>
.production-batches { display: grid; grid-template-columns: minmax(260px, 34%) 1fr; gap: 16px; flex: 1; min-height: 0; }
.production-batches__list, .production-batches__detail { min-width: 0; overflow: auto; border: 1px solid var(--dq-border-subtle); border-radius: var(--dq-radius-control); }
.production-batches__row { display: flex; width: 100%; flex-direction: column; gap: 6px; padding: 12px; border: 0; border-bottom: 1px solid var(--dq-border-subtle); color: var(--dq-label-primary); background: transparent; text-align: left; cursor: pointer; }
.production-batches__row.is-selected { background: color-mix(in srgb, var(--dq-accent) 8%, transparent); }
.production-batches__row-top { display: flex; justify-content: space-between; gap: 8px; }
.production-batches__model, .production-batches__counts { overflow: hidden; color: var(--dq-label-tertiary); font-size: var(--dq-font-size-caption); text-overflow: ellipsis; white-space: nowrap; }
.production-batches__bar { height: 3px; overflow: hidden; border-radius: 3px; background: var(--dq-surface-inset); }
.production-batches__bar i { display: block; height: 100%; background: var(--dq-accent); }
.production-batches__detail { padding: 16px; }
.production-batches__detail-head { display: flex; justify-content: space-between; gap: 12px; align-items: flex-start; }
.production-batches__detail-head h3 { margin: 0; }
.production-batches__detail-head p { color: var(--dq-label-tertiary); font-size: var(--dq-font-size-caption); word-break: break-all; }
.production-batches__actions, .production-batches__result-tools { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
.production-batches__result-tools { margin: 16px 0 10px; }
.production-batches__result-tools > span { margin-left: auto; color: var(--dq-label-tertiary); }
.production-batches__asset-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 10px; }
.production-batches__asset-grid article { position: relative; overflow: hidden; border: 1px solid var(--dq-border-subtle); border-radius: var(--dq-radius-control); }
.production-batches__asset-grid article.is-selected { border-color: var(--dq-accent); box-shadow: 0 0 0 1px var(--dq-accent); }
.production-batches__asset-grid img { display: block; width: 100%; aspect-ratio: 1; object-fit: cover; }
.production-batches__asset-select { position: absolute; z-index: 1; inset: 0 0 52px; border: 0; background: transparent; cursor: pointer; }
.production-batches__favorite { position: absolute; z-index: 2; top: 6px; right: 6px; width: 30px; height: 30px; border: 0; border-radius: 50%; color: #f2b84b; background: var(--dq-bg-base); cursor: pointer; }
.production-batches__asset-grid article > div { display: flex; flex-direction: column; gap: 3px; padding: 7px; }
.production-batches__asset-grid article > div span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.production-batches__asset-grid code { color: var(--dq-label-tertiary); }
.production-batches__tasks { display: flex; flex-direction: column; gap: 5px; margin-top: 18px; }
.production-batches__tasks h4 { margin: 0; }
.production-batches__tasks button { display: flex; justify-content: space-between; gap: 12px; padding: 8px; border: 1px solid var(--dq-border-subtle); color: var(--dq-label-primary); background: transparent; cursor: pointer; }
.production-batches__tasks button span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.production-batches__tasks code { flex-shrink: 0; }
.production-batches__empty { display: grid; place-items: center; padding: 40px; color: var(--dq-label-tertiary); }
.production-batches__upscale { display: flex; flex-direction: column; gap: 12px; }
.production-batches__upscale label { display: grid; grid-template-columns: 1fr 160px; align-items: center; color: var(--dq-label-secondary); }
@media (max-width: 800px) { .production-batches { grid-template-columns: 1fr; } .production-batches__list { max-height: 280px; } }
</style>
