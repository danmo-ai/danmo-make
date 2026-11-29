<template>
  <div class="layout-editor">
    <div class="layout-editor__header">
      <span>{{ $t('create.layoutBoxes') }}</span>
      <DqButton size="sm" type="default" @click="addBox">{{ $t('create.addLayoutBox') }}</DqButton>
    </div>
    <div v-if="modelValue.length" class="layout-editor__workspace">
      <div ref="canvasRef" class="layout-editor__canvas">
        <div
          v-for="(box, index) in modelValue"
          :key="index"
          class="layout-editor__box"
          :class="{ 'layout-editor__box--selected': selected === index }"
          :style="boxStyle(displayBox(box))"
          @pointerdown.prevent="startDrag(index, $event, 'move')"
        >
          <span>{{ box.id }}</span>
          <i class="layout-editor__handle" @pointerdown.stop.prevent="startDrag(index, $event, 'resize')" />
        </div>
      </div>
      <div v-if="selectedBox" class="layout-editor__fields">
        <DqInput v-model="selectedBox.id" size="sm" :label="$t('create.layoutBoxId')" @change="sanitizeIds" />
        <DqInput v-model="selectedBox.desc" size="sm" :label="$t('create.layoutBoxDescription')" />
        <DqSelect v-if="referenceCount" v-model="selectedBox.from" size="sm" :label="$t('create.layoutBoxSource')" @change="sourceChanged">
          <DqOption value="target" :label="$t('create.layoutTarget')" />
          <DqOption v-for="index in referenceCount" :key="index" :value="`ref_image_${index - 1}`" :label="$t('create.pictureIndex', { n: index })" />
        </DqSelect>
        <div v-if="!referenceCount" class="layout-editor__coords">
          <DqInput v-for="(_, index) in 4" :key="index" v-model.number="selectedBox.bbox![index]" type="number" size="sm" min="0" max="1" step="0.01" :label="coordLabel(index)" @change="normalizeBox(selectedBox.bbox!)" />
        </div>
        <template v-else>
          <div v-if="selectedBox.from !== 'target'" class="layout-editor__coords">
            <span>{{ $t('create.layoutSourceBox') }}</span>
            <DqInput v-for="(_, index) in 4" :key="index" v-model.number="selectedBox.src_bbox![index]" type="number" size="sm" min="0" max="1" step="0.01" :label="coordLabel(index)" @change="normalizeBox(selectedBox.src_bbox!)" />
          </div>
          <div class="layout-editor__coords">
            <span>{{ $t('create.layoutTargetBox') }}</span>
            <DqInput v-for="(_, index) in 4" :key="index" v-model.number="selectedBox.tgt_bbox![index]" type="number" size="sm" min="0" max="1" step="0.01" :label="coordLabel(index)" @change="normalizeBox(selectedBox.tgt_bbox!)" />
          </div>
        </template>
        <DqButton size="sm" type="default" @click="removeBox(selected)">{{ $t('common.delete') }}</DqButton>
      </div>
    </div>
    <p v-else class="layout-editor__empty">{{ $t('create.layoutBoxEmpty') }}</p>
  </div>
</template>

<script setup lang="ts">
import { computed, nextTick, ref } from 'vue';
import { DqButton, DqInput, DqOption, DqSelect } from '@danqing/dq-ui';
import type { ImageLayoutBox } from '@/utils/registryParamSchema';

const props = defineProps<{
  modelValue: ImageLayoutBox[];
  referenceCount: number;
}>();
const emit = defineEmits<{
  (event: 'update:modelValue', value: ImageLayoutBox[]): void;
}>();
const selected = ref(0);
const canvasRef = ref<HTMLElement | null>(null);
const selectedBox = computed(() => props.modelValue[selected.value] || null);

function clone(value: ImageLayoutBox[]): ImageLayoutBox[] {
  return value.map((box) => ({ ...box, bbox: box.bbox ? [...box.bbox] : undefined, src_bbox: box.src_bbox ? [...box.src_bbox] : undefined, tgt_bbox: box.tgt_bbox ? [...box.tgt_bbox] : undefined }));
}

function update(value: ImageLayoutBox[]) {
  emit('update:modelValue', value);
}

function addBox() {
  const id = `obj_${props.modelValue.length + 1}`;
  const coordinates: [number, number, number, number] = [0.1, 0.1, 0.55, 0.55];
  const box: ImageLayoutBox = props.referenceCount
    ? { id, desc: '', from: 'target', src_bbox: undefined, tgt_bbox: coordinates }
    : { id, desc: '', bbox: coordinates };
  update([...clone(props.modelValue), box]);
  selected.value = props.modelValue.length;
  nextTick(() => update(clone(props.modelValue)));
}

function removeBox(index: number) {
  update(clone(props.modelValue).filter((_, current) => current !== index));
  selected.value = Math.max(0, selected.value - 1);
}

function displayBox(box: ImageLayoutBox): [number, number, number, number] {
  return (box.bbox || box.src_bbox || box.tgt_bbox || [0, 0, 1, 1]) as [number, number, number, number];
}

function boxStyle(box: [number, number, number, number]) {
  return {
    left: `${box[1] * 100}%`, top: `${box[0] * 100}%`,
    width: `${(box[3] - box[1]) * 100}%`, height: `${(box[2] - box[0]) * 100}%`,
  };
}

function startDrag(index: number, event: PointerEvent, mode: 'move' | 'resize') {
  selected.value = index;
  const rect = canvasRef.value?.getBoundingClientRect();
  if (!rect) return;
  const original = [...displayBox(props.modelValue[index])] as [number, number, number, number];
  const startX = event.clientX;
  const startY = event.clientY;
  const move = (current: PointerEvent) => {
    const boxes = clone(props.modelValue);
    const box = boxes[index];
    const dx = (current.clientX - startX) / rect.width;
    const dy = (current.clientY - startY) / rect.height;
    let next = [...original] as [number, number, number, number];
    if (mode === 'move') {
      const width = original[3] - original[1];
      const height = original[2] - original[0];
      const left = Math.min(1 - width, Math.max(0, original[1] + dx));
      const top = Math.min(1 - height, Math.max(0, original[0] + dy));
      next = [top, left, top + height, left + width];
    } else {
      next[2] = Math.min(1, Math.max(original[0] + 0.01, original[2] + dy));
      next[3] = Math.min(1, Math.max(original[1] + 0.01, original[3] + dx));
    }
    if (box.bbox) box.bbox = next;
    else if (box.src_bbox) box.src_bbox = next;
    else box.tgt_bbox = next;
    update(boxes);
  };
  const up = () => {
    window.removeEventListener('pointermove', move);
    window.removeEventListener('pointerup', up);
  };
  window.addEventListener('pointermove', move);
  window.addEventListener('pointerup', up, { once: true });
}

function normalizeBox(box: [number, number, number, number]) {
  const values = box.map((value) => Math.min(1, Math.max(0, Number(value) || 0)));
  box[0] = values[0];
  box[1] = values[1];
  box[2] = Math.max(box[0] + 0.01, Math.min(1, values[2]));
  box[3] = Math.max(box[1] + 0.01, Math.min(1, values[3]));
  update(clone(props.modelValue));
}

function sanitizeIds() {
  const seen = new Set<string>();
  for (const box of props.modelValue) {
    box.id = box.id.trim().replace(/[^A-Za-z0-9_]/g, '_') || `obj_${seen.size + 1}`;
    if (!/^[A-Za-z]/.test(box.id)) box.id = `obj_${box.id}`;
    while (seen.has(box.id)) box.id += '_';
    seen.add(box.id);
  }
  update(clone(props.modelValue));
}

function sourceChanged() {
  for (const box of props.modelValue) {
    if (box.from === 'target') box.src_bbox = undefined;
    else box.src_bbox ||= [...(box.tgt_bbox || [0.1, 0.1, 0.55, 0.55])];
  }
  update(clone(props.modelValue));
}

function coordLabel(index: number): string {
  return ['Y1', 'X1', 'Y2', 'X2'][index];
}
</script>

<style scoped>
.layout-editor { margin-top: 8px; }
.layout-editor__header { display: flex; align-items: center; justify-content: space-between; font-size: var(--dq-font-size-caption); }
.layout-editor__workspace { display: grid; grid-template-columns: minmax(180px, 1fr) minmax(180px, 1fr); gap: 10px; margin-top: 8px; }
.layout-editor__canvas { position: relative; aspect-ratio: 4 / 3; border: 1px solid var(--dq-border-default); border-radius: 8px; background: var(--dq-bg-surface); overflow: hidden; }
.layout-editor__box { position: absolute; border: 1.5px solid var(--dq-color-primary); background: color-mix(in srgb, var(--dq-color-primary) 10%, transparent); cursor: move; touch-action: none; }
.layout-editor__box--selected { border-width: 2px; }
.layout-editor__box span { position: absolute; top: 2px; left: 3px; max-width: 90%; overflow: hidden; text-overflow: ellipsis; font-size: 10px; white-space: nowrap; }
.layout-editor__handle { position: absolute; right: -3px; bottom: -3px; width: 9px; height: 9px; background: var(--dq-color-primary); cursor: nwse-resize; }
.layout-editor__fields { display: flex; flex-direction: column; gap: 7px; }
.layout-editor__coords { display: grid; grid-template-columns: 1fr 1fr; gap: 4px; }
.layout-editor__coords > span { grid-column: 1 / -1; font-size: var(--dq-font-size-caption); color: var(--dq-text-secondary); }
.layout-editor__empty { color: var(--dq-text-secondary); font-size: var(--dq-font-size-caption); }
@media (max-width: 640px) { .layout-editor__workspace { grid-template-columns: 1fr; } }
</style>
