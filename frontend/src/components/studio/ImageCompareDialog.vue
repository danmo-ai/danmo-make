<template>
  <DqDialog v-model:open="visible" :title="$t('production.compareTitle')" width="96%">
    <div class="image-compare">
      <div class="image-compare__toolbar">
        <span>{{ $t('production.compareHint') }}</span>
        <DqButton size="sm" @click="zoom = Math.max(1, zoom - 0.25)">−</DqButton>
        <DqButton size="sm" @click="reset">{{ Math.round(zoom * 100) }}%</DqButton>
        <DqButton size="sm" @click="zoom = Math.min(8, zoom + 0.25)">+</DqButton>
      </div>
      <div class="image-compare__grid" :style="{ gridTemplateColumns: `repeat(${items.length}, minmax(0, 1fr))` }">
        <section v-for="item in items" :key="item.path" class="image-compare__item">
          <div
            class="image-compare__stage"
            @pointerdown="onPointerDown"
            @pointermove="onPointerMove"
            @pointerup="onPointerUp"
            @pointercancel="onPointerUp"
            @wheel.prevent="onWheel"
          >
            <img :src="api.gallery.getImageUrl(item.path)" :alt="item.name" :style="imageStyle" draggable="false" />
          </div>
          <div class="image-compare__meta">
            <strong>{{ item.prompt || item.name }}</strong>
            <span>{{ item.model }} · {{ item.width }}×{{ item.height }}</span>
            <code>seed {{ item.metadata?.seed ?? '—' }}</code>
            <span>{{ $t('gallery.steps') }} {{ item.metadata?.steps ?? '—' }} · CFG {{ item.metadata?.guidance ?? '—' }}</span>
          </div>
        </section>
      </div>
    </div>
  </DqDialog>
</template>

<script setup lang="ts">
import { computed, ref, watch } from 'vue';
import { api } from '@/utils/api';
import type { GalleryItem } from '@/types';

const props = defineProps<{ open: boolean; items: GalleryItem[] }>();
const emit = defineEmits<{ (e: 'update:open', value: boolean): void }>();
const visible = computed({ get: () => props.open, set: (value) => emit('update:open', value) });
const zoom = ref(1);
const panX = ref(0);
const panY = ref(0);
const dragging = ref(false);
let lastX = 0;
let lastY = 0;
const imageStyle = computed(() => ({
  transform: `translate(${panX.value}px, ${panY.value}px) scale(${zoom.value})`,
}));

watch(() => props.open, (open) => { if (open) reset(); });
function reset() { zoom.value = 1; panX.value = 0; panY.value = 0; }
function onWheel(event: WheelEvent) {
  zoom.value = Math.max(1, Math.min(8, zoom.value + (event.deltaY < 0 ? 0.2 : -0.2)));
  if (zoom.value === 1) { panX.value = 0; panY.value = 0; }
}
function onPointerDown(event: PointerEvent) {
  if (zoom.value <= 1) return;
  dragging.value = true;
  lastX = event.clientX;
  lastY = event.clientY;
  (event.currentTarget as HTMLElement).setPointerCapture(event.pointerId);
}
function onPointerMove(event: PointerEvent) {
  if (!dragging.value) return;
  panX.value += event.clientX - lastX;
  panY.value += event.clientY - lastY;
  lastX = event.clientX;
  lastY = event.clientY;
}
function onPointerUp(event: PointerEvent) {
  dragging.value = false;
  const target = event.currentTarget as HTMLElement;
  if (target.hasPointerCapture(event.pointerId)) target.releasePointerCapture(event.pointerId);
}
</script>

<style scoped>
.image-compare { display: flex; flex-direction: column; gap: 10px; min-height: 60vh; }
.image-compare__toolbar { display: flex; justify-content: flex-end; gap: 6px; align-items: center; color: var(--dq-label-tertiary); font-size: var(--dq-font-size-caption); }
.image-compare__toolbar > span { margin-right: auto; }
.image-compare__grid { display: grid; gap: 8px; flex: 1; min-height: 0; }
.image-compare__item { display: flex; min-width: 0; flex-direction: column; gap: 8px; }
.image-compare__stage { flex: 1; min-height: 46vh; overflow: hidden; border: 1px solid var(--dq-border-subtle); border-radius: var(--dq-radius-control); background: var(--dq-surface-inset); cursor: grab; touch-action: none; }
.image-compare__stage img { width: 100%; height: 100%; object-fit: contain; transform-origin: center; transition: transform 80ms linear; }
.image-compare__meta { display: flex; flex-direction: column; gap: 3px; color: var(--dq-label-secondary); font-size: var(--dq-font-size-caption); }
.image-compare__meta strong { max-height: 48px; overflow: hidden; color: var(--dq-label-primary); }
</style>
