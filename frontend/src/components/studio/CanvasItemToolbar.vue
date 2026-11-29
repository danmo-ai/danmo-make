<template>
  <div
    v-if="visible && item"
    class="canvas-item-toolbar dq-glass--popover"
    :style="toolbarStyle"
    @mousedown.stop
  >
    <span class="canvas-item-toolbar__label">{{ toolbarLabel }}</span>

    <template v-if="pageMedia === 'image' && isImage">
      <ComposerIconTip :content="$t('action.image.rewrite')">
        <DqIconButton
          type="text"
          size="sm"
          :label="$t('action.image.rewrite')"
          @click="$emit('action', 'quick-reference')"
        >
          <DqIcon :size="14"><Pencil /></DqIcon>
        </DqIconButton>
      </ComposerIconTip>
      <ComposerIconTip :content="$t('action.image.retouch')">
        <DqIconButton
          type="text"
          size="sm"
          :label="$t('action.image.retouch')"
          @click="$emit('action', 'retouch')"
        >
          <DqIcon :size="14"><Brush /></DqIcon>
        </DqIconButton>
      </ComposerIconTip>
      <ComposerIconTip :content="$t('action.image.extend')">
        <DqIconButton
          type="text"
          size="sm"
          :label="$t('action.image.extend')"
          @click="$emit('action', 'extend')"
        >
          <DqIcon :size="14"><Grid /></DqIcon>
        </DqIconButton>
      </ComposerIconTip>
      <ComposerIconTip :content="$t('action.image.upscale')">
        <DqIconButton
          type="text"
          size="sm"
          :label="$t('action.image.upscale')"
          @click="$emit('action', 'upscale')"
        >
          <DqIcon :size="14"><ZoomIn /></DqIcon>
        </DqIconButton>
      </ComposerIconTip>
    </template>

    <template v-else-if="pageMedia === 'video' && isImage">
      <ComposerIconTip :content="$t('action.video.animate')">
        <DqIconButton
          type="text"
          size="sm"
          :label="$t('action.video.animate')"
          @click="$emit('action', 'quick-animate')"
        >
          <DqIcon :size="14"><VideoCamera /></DqIcon>
        </DqIconButton>
      </ComposerIconTip>
    </template>

    <template v-else-if="pageMedia === 'video' && isVideo">
      <ComposerIconTip :content="$t('action.video.edit')">
        <DqIconButton
          type="text"
          size="sm"
          :label="$t('action.video.edit')"
          @click="$emit('action', 'quick-animate-video')"
        >
          <DqIcon :size="14"><VideoCamera /></DqIcon>
        </DqIconButton>
      </ComposerIconTip>
      <ComposerIconTip :content="$t('action.video.upscale')">
        <DqIconButton
          type="text"
          size="sm"
          :label="$t('action.video.upscale')"
          @click="$emit('action', 'upscale')"
        >
          <DqIcon :size="14"><ZoomIn /></DqIcon>
        </DqIconButton>
      </ComposerIconTip>
    </template>

    <template v-else-if="pageMedia === 'audio' && isAudio">
      <ComposerIconTip
        v-for="action in audioEditActions"
        :key="action.command"
        :content="$t(action.labelKey)"
      >
        <DqIconButton
          type="text"
          size="sm"
          :label="$t(action.labelKey)"
          @click="$emit('action', action.command)"
        >
          <DqIcon :size="14"><component :is="action.icon" /></DqIcon>
        </DqIconButton>
      </ComposerIconTip>
    </template>

    <ComposerIconTip v-if="hasWorkflow" :content="$t('canvas.branchGenerate')">
      <DqIconButton
        type="text"
        size="sm"
        :label="$t('canvas.branchGenerate')"
        @click="$emit('action', 'branch')"
      >
        <DqIcon :size="14"><Plus /></DqIcon>
      </DqIconButton>
    </ComposerIconTip>

    <DqDropdown trigger="click" size="sm" @command="(cmd: string) => $emit('action', cmd)">
      <DqIconButton
        type="text"
        size="sm"
        :label="$t('canvas.moreMenu')"
        :title="$t('canvas.moreMenu')"
      >
        <DqIcon :size="14"><Menu /></DqIcon>
      </DqIconButton>
      <template #dropdown>
        <DqDropdownMenu>
          <template v-if="pageMedia === 'image' && isImage">
            <DqDropdownItem command="quick-control">
              {{ $t('canvas.guideBranch') }}
            </DqDropdownItem>
            <DqDropdownItem command="use-reference">
              {{ $t('canvas.useAsReference') }}
            </DqDropdownItem>
            <DqDropdownItem command="use-control">
              {{ $t('canvas.useAsControl') }}
            </DqDropdownItem>
            <DqDropdownItem divided command="export-png">
              {{ $t('canvas.exportNodePng') }}
            </DqDropdownItem>
          </template>
          <template v-else-if="pageMedia === 'video' && isImage">
            <DqDropdownItem command="use-start-frame">
              {{ $t('canvas.useAsStartFrame') }}
            </DqDropdownItem>
            <DqDropdownItem command="use-tail-frame">
              {{ $t('canvas.useAsTailFrame') }}
            </DqDropdownItem>
          </template>
          <template v-else-if="pageMedia === 'video' && isVideo">
            <DqDropdownItem command="use-video-source">
              {{ $t('canvas.useAsVideoSource') }}
            </DqDropdownItem>
          </template>
          <template v-else-if="pageMedia === 'audio' && isAudio">
            <DqDropdownItem command="use-cover-source">
              {{ $t('canvas.useAsCoverSource') }}
            </DqDropdownItem>
          </template>
          <DqDropdownItem command="snap-staging">
            {{ $t('canvas.snapStagingToNode') }}
          </DqDropdownItem>
          <DqDropdownItem command="rename">
            {{ $t('canvas.renameNode') }}
          </DqDropdownItem>
          <DqDropdownItem command="save-note">
            {{ $t('canvas.savePromptAsNote') }}
          </DqDropdownItem>
          <DqDropdownItem command="lineage">
            {{ $t('gallery.lineage') }}
          </DqDropdownItem>
          <DqDropdownItem
            v-if="(pageMedia === 'image' && isImage) || (pageMedia === 'video' && (isImage || isVideo))"
            command="copilot-image-to-prompt"
          >
            {{ $t('canvas.copilotImageToPrompt') }}
          </DqDropdownItem>
          <DqDropdownItem
            v-if="pageMedia === 'image' && isImage"
            command="copilot-analyze"
          >
            {{ $t('canvas.copilotAnalyze') }}
          </DqDropdownItem>
          <DqDropdownItem command="ai-describe">
            {{ $t('canvas.aiDescribe') }}
          </DqDropdownItem>
          <DqDropdownItem command="ai-describe-text">
            {{ $t('canvas.aiDescribeTextOnly') }}
          </DqDropdownItem>
          <DqDropdownItem
            v-if="pageMedia === 'image' && isImage"
            command="train-lora"
          >
            {{ $t('loraTrain.saveToDataset') }}
          </DqDropdownItem>
          <DqDropdownItem divided command="download">
            {{ $t('gallery.download') }}
          </DqDropdownItem>
          <DqDropdownItem divided command="delete-asset">
            <span class="canvas-item-toolbar__danger">{{ $t('canvas.deleteAsset') }}</span>
          </DqDropdownItem>
        </DqDropdownMenu>
      </template>
    </DqDropdown>

    <span class="canvas-item-toolbar__sep" aria-hidden="true" />

    <ComposerIconTip :content="$t('canvas.removeFromCanvas')">
      <DqIconButton
        type="text"
        size="sm"
        :label="$t('canvas.removeFromCanvas')"
        @click="$emit('action', 'remove')"
      >
        <DqIcon :size="14"><Close /></DqIcon>
      </DqIconButton>
    </ComposerIconTip>
  </div>
</template>

<script setup lang="ts">
import { computed } from 'vue';
import { useI18n } from 'vue-i18n';
import { lineageRelationLabel } from '@/utils/lineageRelationLabel';
import {
  Brush,
  Close,
  Download,
  Grid,
  Headset,
  Menu,
  Pencil,
  Plus,
  VideoCamera,
  ZoomIn,
} from '@danqing/dq-shell';
import type { GalleryItem } from '@/types';
import {
  isAudioGalleryItem,
  isImageGalleryItem,
  isVideoGalleryItem,
} from '@/utils/canvasAssets';
import ComposerIconTip from '@/components/studio/ComposerIconTip.vue';

const props = defineProps<{
  visible: boolean;
  item: GalleryItem | null;
  left: number;
  top: number;
  placement?: 'above' | 'below';
  nodeHeight?: number;
  media?: import('@/composables/useCanvasStore').CanvasMedia;
  describing?: boolean;
}>();

defineEmits<{
  (e: 'action', action: string): void;
}>();

const { t: $t } = useI18n();

const audioEditActions = [
  { command: 'audio-cover', labelKey: 'action.audio.cover', icon: Headset },
  { command: 'audio-repaint', labelKey: 'action.audio.repaint', icon: Brush },
  { command: 'audio-lego', labelKey: 'action.audio.lego', icon: Plus },
  { command: 'audio-extract', labelKey: 'action.audio.extract', icon: Download },
  { command: 'audio-complete', labelKey: 'action.audio.complete', icon: Grid },
];

const pageMedia = computed(() => props.media || 'image');

const toolbarLabel = computed(() => {
  const rt = String(props.item?.metadata?.relation_type || '').trim();
  if (rt && rt !== 'create') return lineageRelationLabel(rt);
  return $t('canvas.nodeToolbarLabel');
});

const isAudio = computed(() => (props.item ? isAudioGalleryItem(props.item) : false));
const isVideo = computed(() => (props.item ? isVideoGalleryItem(props.item) : false));
const isImage = computed(() => (props.item ? isImageGalleryItem(props.item) : false));

const hasWorkflow = computed(
  () =>
    (pageMedia.value === 'image' && isImage.value) ||
    (pageMedia.value === 'video' && (isImage.value || isVideo.value)) ||
    (pageMedia.value === 'audio' && isAudio.value),
);

const toolbarStyle = computed(() => {
  const below = props.placement === 'below';
  const offset = below ? (props.nodeHeight ?? 0) + 10 : 0;
  return {
    left: `${props.left}px`,
    top: `${props.top}px`,
    transform: below
      ? `translate(-50%, ${offset}px)`
      : 'translate(-50%, calc(-100% - 10px))',
  };
});
</script>

<style scoped>
.canvas-item-toolbar {
  position: absolute;
  z-index: 60;
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 2px;
  max-width: min(96vw, 420px);
  padding: 4px 6px;
  border-radius: 10px;
  pointer-events: auto;
  box-shadow: var(--dq-shadow-md);
}

.canvas-item-toolbar__label {
  font-size: var(--dq-font-size-caption);
  font-weight: 600;
  color: var(--dq-label-tertiary);
  padding: 0 4px 0 2px;
  white-space: nowrap;
}

.canvas-item-toolbar__sep {
  width: 1px;
  height: 18px;
  margin: 0 2px;
  background: var(--dq-border-subtle);
  opacity: 0.7;
}

.canvas-item-toolbar__menu-hint {
  font-size: var(--dq-font-size-caption);
  color: var(--dq-label-secondary);
  white-space: normal;
  line-height: 1.35;
}

.canvas-item-toolbar__danger {
  color: var(--dq-danger);
}
</style>
