<template>
  <DqDialog v-model:open="visible" :title="$t('production.recipeTitle')" width="560px">
    <div class="image-recipe-manager">
      <div class="image-recipe-manager__save">
        <DqInput v-model="name" size="sm" :placeholder="$t('production.recipeNamePlaceholder')" />
        <label class="image-recipe-manager__prompt-toggle">
          <input v-model="includePrompt" type="checkbox" />
          {{ $t('production.recipeIncludePrompt') }}
        </label>
        <DqButton type="primary" size="sm" :disabled="!name.trim() || saving" @click="save">
          {{ $t('production.recipeSave') }}
        </DqButton>
      </div>
      <p class="image-recipe-manager__hint">{{ $t('production.recipeHint') }}</p>
      <div v-if="!entries.length" class="image-recipe-manager__empty">{{ $t('production.recipeEmpty') }}</div>
      <ul v-else class="image-recipe-manager__list">
        <li v-for="[recipeName, recipe] in entries" :key="recipeName">
          <button type="button" class="image-recipe-manager__identity" @click="$emit('load', recipeName)">
            <strong>{{ recipeName }}</strong>
            <span>{{ recipe.model }}<template v-if="recipe.version">:{{ recipe.version }}</template></span>
          </button>
          <DqButton size="sm" @click="$emit('load', recipeName)">{{ $t('production.recipeLoad') }}</DqButton>
          <DqIconButton type="text" size="sm" :label="$t('common.delete')" @click="$emit('delete', recipeName)">
            <DqIcon :size="14"><Delete /></DqIcon>
          </DqIconButton>
        </li>
      </ul>
    </div>
  </DqDialog>
</template>

<script setup lang="ts">
import { computed, ref, watch } from 'vue';
import { Delete } from '@danqing/dq-shell';
import { toast } from '@/utils/feedback';
import { $tt } from '@/utils/i18n';
import type { ImageGenerationRecipe } from '@/types';

const props = defineProps<{
  open: boolean;
  recipes: Record<string, ImageGenerationRecipe>;
  saving?: boolean;
  currentName?: string;
}>();
const emit = defineEmits<{
  (e: 'update:open', value: boolean): void;
  (e: 'save', payload: { name: string; includePrompt: boolean }): void;
  (e: 'load', name: string): void;
  (e: 'delete', name: string): void;
}>();

const visible = computed({ get: () => props.open, set: (value) => emit('update:open', value) });
const name = ref('');
const includePrompt = ref(false);
const entries = computed(() => Object.entries(props.recipes || {}));

watch(() => props.open, (open) => {
  if (open) name.value = props.currentName || '';
});

function save() {
  if (!name.value.trim()) {
    toast.warning($tt('production.recipeNameRequired'));
    return;
  }
  emit('save', { name: name.value.trim(), includePrompt: includePrompt.value });
}
</script>

<style scoped>
.image-recipe-manager { display: flex; flex-direction: column; gap: 14px; }
.image-recipe-manager__save { display: grid; grid-template-columns: 1fr auto; gap: 10px; align-items: center; }
.image-recipe-manager__prompt-toggle { grid-column: 1; display: flex; gap: 7px; align-items: center; color: var(--dq-label-secondary); font-size: var(--dq-font-size-caption); }
.image-recipe-manager__save > .dq-button { grid-column: 2; grid-row: 1 / span 2; }
.image-recipe-manager__hint { margin: 0; color: var(--dq-label-tertiary); font-size: var(--dq-font-size-caption); line-height: 1.5; }
.image-recipe-manager__empty { padding: 24px; text-align: center; color: var(--dq-label-tertiary); }
.image-recipe-manager__list { display: flex; flex-direction: column; gap: 6px; max-height: 360px; margin: 0; padding: 0; overflow: auto; list-style: none; }
.image-recipe-manager__list li { display: flex; gap: 8px; align-items: center; padding: 8px; border: 1px solid var(--dq-border-subtle); border-radius: var(--dq-radius-control); }
.image-recipe-manager__identity { display: flex; flex: 1; min-width: 0; flex-direction: column; gap: 3px; padding: 0; border: 0; color: var(--dq-label-primary); background: transparent; text-align: left; cursor: pointer; }
.image-recipe-manager__identity strong, .image-recipe-manager__identity span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.image-recipe-manager__identity span { color: var(--dq-label-tertiary); font-size: var(--dq-font-size-caption); }
</style>
