<template>
  <WorkspaceLayout class="llm-page">
    <template #sidebar>
      <WorkspaceSidebar :title="$t('llm.title')" :description="$t('llm.historySubtitle')">
        <template #icon><DqIcon><Bot /></DqIcon></template>
        <DqButton block size="sm" @click="createChat">
          <DqIcon><Plus /></DqIcon>{{ $t('llm.newChat') }}
        </DqButton>
        <div v-dq-loading="!historyLoaded" class="llm-page__history">
          <div
            v-for="chat in history"
            :key="chat.id"
            class="llm-page__history-row"
            :class="{ 'is-active': active?.id === chat.id }"
          >
            <button type="button" class="llm-page__history-select" @click="selectChat(chat.id)">
              <span class="llm-page__history-title">{{ chat.title || $t('llm.untitled') }}</span>
              <span class="llm-page__history-model">{{ modelLabel(chat.model) }}</span>
            </button>
            <DqIconButton
              type="text"
              size="sm"
              class="llm-page__history-delete"
              :label="$t('llm.deleteChat')"
              @click.stop="requestDelete(chat.id)"
            >
              <DqIcon :size="13"><Delete /></DqIcon>
            </DqIconButton>
          </div>
        </div>
        <template #footer>
          <div class="llm-page__sidebar-footer">
            <DqTag size="sm" :type="installedModels.length ? 'success' : 'warning'" effect="plain">
              {{ installedModels.length ? $t('llm.modelReady') : $t('llm.noModel') }}
            </DqTag>
            <DqButton type="text" size="sm" @click="goToModels">{{ $t('llm.manageModels') }}</DqButton>
          </div>
        </template>
      </WorkspaceSidebar>
    </template>

    <section v-if="active" class="llm-page__main" @dragover.prevent @drop.prevent="onDrop">
      <WorkspaceHeader :title="active.title || $t('llm.untitled')">
        <template #icon><DqIcon><Bot /></DqIcon></template>
        <template #filters>
          <div class="llm-page__model-controls">
            <ModelSelect
              :model-value="active.model"
              :options="modelOptions"
              :placeholder="$t('llm.selectModel')"
              :disabled="running"
              @update:model-value="onModelChange"
            />
            <DqSelect
              v-if="reasoningSupported"
              v-model="active.params.reasoning_effort"
              size="sm"
              class="llm-page__effort"
              :disabled="running"
              :aria-label="$t('llm.reasoningEffort')"
            >
              <DqOption value="off" :label="$t('llm.effortOff')" />
              <DqOption value="low" :label="$t('llm.effortLow')" />
              <DqOption value="medium" :label="$t('llm.effortMedium')" />
              <DqOption value="high" :label="$t('llm.effortHigh')" />
            </DqSelect>
          </div>
        </template>
        <template #actions>
          <DqIconButton type="text" size="sm" :label="$t('llm.parameters')" @click="settingsOpen = true">
            <DqIcon :size="16"><Setting /></DqIcon>
          </DqIconButton>
        </template>
      </WorkspaceHeader>

      <div ref="messageScroller" class="llm-page__messages">
        <DqEmpty
          v-if="!active.messages.length"
          class="llm-page__empty"
          :description="$t('llm.emptyHint')"
        >
          <DqIcon :size="32"><Bot /></DqIcon>
        </DqEmpty>
        <article
          v-for="message in active.messages"
          :key="message.id"
          class="llm-message"
          :class="[`llm-message--${message.role}`, `llm-message--${message.status || 'done'}`]"
        >
          <div class="llm-message__role">
            <span>{{ message.role === 'user' ? $t('llm.you') : modelLabel(active.model) }}</span>
            <DqTag v-if="message.status === 'streaming'" size="sm" type="info" effect="plain">
              {{ $t('llm.generating') }}
            </DqTag>
            <DqTag v-else-if="message.status === 'cancelled'" size="sm" type="warning" effect="plain">
              {{ $t('llm.cancelled') }}
            </DqTag>
            <DqTag v-else-if="message.finishReason === 'length'" size="sm" type="warning" effect="plain">
              {{ $t('llm.lengthLimited') }}
            </DqTag>
          </div>

          <div v-if="message.attachments?.length" class="llm-message__images">
            <img
              v-for="image in message.attachments"
              :key="image.url"
              :src="image.url"
              :alt="image.name"
              class="llm-message__image"
            />
          </div>

          <div v-if="editingId === message.id" class="llm-message__editing">
            <DqInput v-model="editingText" type="textarea" :rows="4" resize="vertical" />
            <div class="llm-message__actions">
              <DqButton size="sm" @click="commitEdit(message.id)">{{ $t('llm.resend') }}</DqButton>
              <DqButton size="sm" type="text" @click="editingId = ''">{{ $t('common.cancel') }}</DqButton>
            </div>
          </div>
          <template v-else>
            <details v-if="message.reasoning_content" class="llm-message__reasoning">
              <summary>{{ $t('llm.reasoning') }}</summary>
              <div class="llm-message__text llm-message__text--reasoning">{{ message.reasoning_content }}</div>
            </details>
            <div v-if="message.content" class="llm-message__text">{{ message.content }}</div>
            <div v-else-if="message.status === 'streaming' && !message.reasoning_content" class="llm-message__thinking">
              {{ $t('llm.thinking') }}
            </div>
            <p v-if="message.error" class="llm-message__error">{{ message.error }}</p>
          </template>

          <div v-if="message.status !== 'streaming' && editingId !== message.id" class="llm-message__actions">
            <DqIconButton
              v-if="message.content"
              type="text"
              size="sm"
              :label="$t('llm.copy')"
              @click="copyText(messageText(message))"
            >
              <DqIcon :size="13"><CopyDocument /></DqIcon>
            </DqIconButton>
            <DqButton
              v-if="message.role === 'user'"
              type="text"
              size="sm"
              :disabled="running"
              @click="beginEdit(message)"
            >
              {{ $t('llm.edit') }}
            </DqButton>
            <DqButton
              v-if="message.role === 'assistant' && message.id === active.messages[active.messages.length - 1]?.id"
              type="text"
              size="sm"
              :disabled="running"
              @click="regenerate"
            >
              {{ $t('llm.regenerate') }}
            </DqButton>
          </div>
        </article>
        <div ref="scrollAnchor" aria-hidden="true" />
      </div>

      <div class="llm-composer">
        <div v-if="attachments.length" class="llm-composer__attachments">
          <div v-for="(image, index) in attachments" :key="image.url" class="llm-composer__attachment">
            <img :src="image.url" :alt="image.name" />
            <DqIconButton type="text" size="sm" :label="$t('llm.removeImage')" @click="attachments.splice(index, 1)">
              <DqIcon :size="12"><Close /></DqIcon>
            </DqIconButton>
          </div>
        </div>
        <p v-if="attachments.length && !visionSupported" class="llm-composer__warning">
          {{ $t('llm.visionRequired') }}
        </p>
        <DqInput
          v-model="draft"
          type="textarea"
          :rows="3"
          resize="none"
          :placeholder="$t('llm.inputPlaceholder')"
          :disabled="!active.model"
          @keydown.meta.enter.prevent="send"
          @keydown.ctrl.enter.prevent="send"
          @paste="onPaste"
        />
        <div class="llm-composer__bottom">
          <div class="llm-composer__tools">
            <input ref="fileInput" type="file" accept="image/*" multiple hidden @change="onFiles" />
            <DqIconButton type="text" size="sm" :label="$t('llm.attachImage')" :disabled="running" @click="fileInput?.click()">
              <DqIcon :size="16"><Upload /></DqIcon>
            </DqIconButton>
            <span class="llm-composer__hint">{{ $t('llm.inputHint') }}</span>
          </div>
          <DqButton v-if="running" type="default" size="sm" @click="stop">
            <DqIcon><Close /></DqIcon>{{ $t('llm.stop') }}
          </DqButton>
          <DqButton v-else size="sm" :disabled="!canSend" @click="send">
            <DqIcon><VideoPlay /></DqIcon>{{ $t('llm.send') }}
          </DqButton>
        </div>
      </div>
    </section>
  </WorkspaceLayout>

  <DqDrawer v-model:open="settingsOpen" :title="$t('llm.parameters')" direction="rtl" size="420px">
    <div v-if="active" class="llm-settings">
      <DqInput
        v-model="active.systemPrompt"
        type="textarea"
        :rows="5"
        :label="$t('llm.systemPrompt')"
        :placeholder="$t('llm.systemPromptPlaceholder')"
      />
      <DqPrefPane>
        <DqPrefRow :label="$t('llm.temperature')">
          <DqInput v-model.number="active.params.temperature" type="number" :min="0" :max="2" :step="0.05" />
        </DqPrefRow>
        <DqPrefRow label="top_p">
          <DqInput v-model.number="active.params.top_p" type="number" :min="0.01" :max="1" :step="0.05" />
        </DqPrefRow>
        <DqPrefRow label="top_k">
          <DqInput v-model.number="active.params.top_k" type="number" :min="0" :step="1" />
        </DqPrefRow>
        <DqPrefRow :label="$t('llm.maxTokens')">
          <DqInput v-model.number="active.params.max_tokens" type="number" :min="1" :max="8192" :step="1" />
        </DqPrefRow>
        <DqPrefRow :label="$t('llm.seed')">
          <DqInput v-model.number="active.params.seed" type="number" :min="0" :step="1" />
        </DqPrefRow>
        <DqPrefRow :label="$t('llm.presencePenalty')">
          <DqInput v-model.number="active.params.presence_penalty" type="number" :min="-2" :max="2" :step="0.1" />
        </DqPrefRow>
      </DqPrefPane>
      <DqButton size="sm" type="text" @click="resetParams">{{ $t('llm.resetParams') }}</DqButton>
    </div>
  </DqDrawer>

  <DqDialog v-model:open="deleteDialog" :title="$t('llm.deleteChatTitle')" width="380px">
    <p>{{ $t('llm.deleteChatConfirm') }}</p>
    <template #footer>
      <DqButton size="sm" @click="deleteDialog = false">{{ $t('common.cancel') }}</DqButton>
      <DqButton size="sm" type="danger" @click="deleteCurrent">{{ $t('common.delete') }}</DqButton>
    </template>
  </DqDialog>
</template>

<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref } from 'vue';
import { useRouter } from 'vue-router';
import {
  Bot,
  Close,
  CopyDocument,
  Delete,
  DqEmpty,
  DqIcon,
  DqIconButton,
  Plus,
  Setting,
  Upload,
  VideoPlay,
} from '@danqing/dq-shell';
import ModelSelect from '@/components/model/ModelSelect.vue';
import WorkspaceHeader from '@/components/workspace/WorkspaceHeader.vue';
import WorkspaceLayout from '@/components/workspace/WorkspaceLayout.vue';
import WorkspaceSidebar from '@/components/workspace/WorkspaceSidebar.vue';
import { useLlmConversations, type LlmConversation, type LlmConversationMessage, type LlmImageAttachment } from '@/composables/useLlmConversations';
import { useRegistryStore } from '@/stores/registry';
import { toast } from '@/utils/feedback';
import { $mn } from '@/utils/i18n';
import { llmClient, type LlmChatParams, type LlmMessage, type ReasoningEffort } from '@/utils/llmClient';
import { DQ_STORAGE, getItem, setItem } from '@/utils/storage';

const router = useRouter();
const registryStore = useRegistryStore();
const { conversations: history, loaded: historyLoaded, load, save, remove } = useLlmConversations();
const active = ref<LlmConversation | null>(null);
const installedModels = ref<string[]>([]);
const draft = ref('');
const attachments = ref<LlmImageAttachment[]>([]);
const fileInput = ref<HTMLInputElement | null>(null);
const running = ref(false);
const settingsOpen = ref(false);
const deleteDialog = ref(false);
const pendingDeleteId = ref('');
const editingId = ref('');
const editingText = ref('');
const messageScroller = ref<HTMLElement | null>(null);
const scrollAnchor = ref<HTMLElement | null>(null);
let controller: AbortController | null = null;

const modelOptions = computed(() => installedModels.value.map((id) => ({
  value: id,
  label: modelLabel(id),
  disabled: false,
})));

const currentConfig = computed(() => {
  const id = active.value?.model.split(':')[0] || '';
  return registryStore.registry?.models?.[id] || null;
});
const visionSupported = computed(() =>
  (currentConfig.value?.parameters as Record<string, unknown> | undefined)?.vision_support === true,
);
const reasoningSupported = computed(() =>
  (currentConfig.value?.parameters as Record<string, unknown> | undefined)?.reasoning_support === true,
);
const canSend = computed(() => {
  if (!active.value?.model || running.value || !visionSupported.value && attachments.value.length > 0) return false;
  return Boolean(draft.value.trim() || attachments.value.length);
});

function modelLabel(id: string): string {
  const bare = id.split(':')[0];
  const config = registryStore.registry?.models?.[bare];
  const name = config ? $mn(config, bare) : bare;
  const version = id.split(':')[1];
  return version ? `${name} · ${version}` : name;
}

function defaultParams(): LlmChatParams {
  return {
    temperature: 0.7,
    top_p: 0.8,
    top_k: 20,
    max_tokens: 1024,
    seed: 0,
    presence_penalty: 0,
    reasoning_effort: (getItem(DQ_STORAGE.LLM_REASONING) as ReasoningEffort | null) || 'medium',
  };
}

function newConversation(): LlmConversation {
  const now = Date.now();
  const preferred = getItem(DQ_STORAGE.LLM_MODEL) || '';
  const model = installedModels.value.includes(preferred)
    ? preferred
    : installedModels.value.find((id) => id.startsWith('qwen3.5-4b:')) || installedModels.value[0] || '';
  return {
    id: crypto.randomUUID(),
    title: '',
    model,
    messages: [],
    params: defaultParams(),
    systemPrompt: '',
    createdAt: now,
    updatedAt: now,
  };
}

async function createChat() {
  stop();
  if (active.value && active.value.messages.length === 0) {
    attachments.value = [];
    draft.value = '';
    return;
  }
  const chat = newConversation();
  active.value = chat;
  attachments.value = [];
  draft.value = '';
  await save(chat);
}

async function selectChat(id: string) {
  if (active.value?.id === id) return;
  stop();
  active.value = history.value.find((chat) => chat.id === id) || null;
  attachments.value = [];
  draft.value = '';
  await scrollToBottom();
}

async function saveActive() {
  if (active.value) await save(active.value);
}

function onModelChange(model: string) {
  if (!active.value) return;
  active.value.model = model;
  setItem(DQ_STORAGE.LLM_MODEL, model);
  if (!reasoningSupported.value) active.value.params.reasoning_effort = 'off';
  void saveActive();
}

function goToModels() {
  setItem(DQ_STORAGE.MODELS_CATEGORY, 'llm_models');
  void router.push({ name: 'models' });
}

function resetParams() {
  if (!active.value) return;
  active.value.params = defaultParams();
  void saveActive();
}

function messageText(message: LlmConversationMessage): string {
  if (typeof message.content === 'string') return message.content;
  return message.content.filter((part) => part.type === 'text').map((part) => part.text).join('\n');
}

function requestMessages(): LlmMessage[] {
  if (!active.value) return [];
  const messages: LlmMessage[] = [];
  if (active.value.systemPrompt.trim()) {
    messages.push({ role: 'system', content: active.value.systemPrompt.trim() });
  }
  for (const message of active.value.messages) {
    if (message.status === 'streaming') continue;
    const text = messageText(message);
    const images = message.attachments || [];
    const content = images.length
      ? [
          ...images.map((image) => ({ type: 'image_url' as const, image_url: { url: image.url } })),
          ...(text ? [{ type: 'text' as const, text }] : []),
        ]
      : text;
    messages.push({
      role: message.role,
      content,
      ...(message.reasoning_content ? { reasoning_content: message.reasoning_content } : {}),
    });
  }
  return messages;
}

async function runCompletion() {
  if (!active.value || running.value || !active.value.model) return;
  const messages = requestMessages();
  const assistant: LlmConversationMessage = {
    id: crypto.randomUUID(),
    role: 'assistant',
    content: '',
    reasoning_content: '',
    status: 'streaming',
  };
  active.value.messages.push(assistant);
  running.value = true;
  controller = new AbortController();
  await scrollToBottom();
  try {
    const done = await llmClient.streamChatCompletion(
      {
        model: active.value.model,
        messages,
        ...active.value.params,
      },
      {
        onReasoning: (text) => {
          assistant.reasoning_content = `${assistant.reasoning_content || ''}${text}`;
          void scrollToBottom();
        },
        onContent: (text) => {
          assistant.content = `${messageText(assistant)}${text}`;
          void scrollToBottom();
        },
        onFinish: (reason) => { assistant.finishReason = reason; },
      },
      controller.signal,
    );
    assistant.status = 'done';
    assistant.finishReason = done.finishReason;
    assistant.usage = done.usage || undefined;
  } catch (error) {
    if ((error as Error).name === 'AbortError') {
      assistant.status = 'cancelled';
    } else {
      assistant.status = 'error';
      assistant.error = error instanceof Error ? error.message : String(error);
    }
  } finally {
    running.value = false;
    controller = null;
    await saveActive();
    await scrollToBottom();
  }
}

async function send() {
  if (!active.value || !canSend.value) return;
  const text = draft.value.trim();
  const images = [...attachments.value];
  const content = images.length
    ? [
        ...images.map((image) => ({ type: 'image_url' as const, image_url: { url: image.url } })),
        ...(text ? [{ type: 'text' as const, text }] : []),
      ]
    : text;
  active.value.messages.push({
    id: crypto.randomUUID(),
    role: 'user',
    content,
    attachments: images,
    status: 'done',
  });
  if (!active.value.title) active.value.title = text.slice(0, 36) || images[0]?.name || 'Chat';
  draft.value = '';
  attachments.value = [];
  await runCompletion();
}

function stop() {
  controller?.abort();
  controller = null;
  running.value = false;
}

async function regenerate() {
  if (!active.value || running.value) return;
  const last = active.value.messages[active.value.messages.length - 1];
  if (last?.role !== 'assistant') return;
  active.value.messages.pop();
  await runCompletion();
}

function beginEdit(message: LlmConversationMessage) {
  editingId.value = message.id;
  editingText.value = messageText(message);
}

async function commitEdit(id: string) {
  if (!active.value || !editingText.value.trim()) return;
  const index = active.value.messages.findIndex((message) => message.id === id);
  if (index < 0) return;
  const message = active.value.messages[index];
  const images = message.attachments || [];
  message.content = images.length
    ? [
        ...images.map((image) => ({ type: 'image_url' as const, image_url: { url: image.url } })),
        { type: 'text' as const, text: editingText.value.trim() },
      ]
    : editingText.value.trim();
  active.value.messages.splice(index + 1);
  editingId.value = '';
  await runCompletion();
}

function requestDelete(id: string) {
  pendingDeleteId.value = id;
  deleteDialog.value = true;
}

async function deleteCurrent() {
  const id = pendingDeleteId.value;
  if (!id) return;
  deleteDialog.value = false;
  const wasActive = active.value?.id === id;
  if (wasActive) stop();
  await remove(id);
  pendingDeleteId.value = '';
  if (wasActive) {
    active.value = history.value[0] || null;
    if (!active.value) await createChat();
  }
}

async function copyText(text: string) {
  try {
    await navigator.clipboard.writeText(text);
    toast.success('Copied');
  } catch {
    toast.error('Copy failed');
  }
}

async function readImage(file: File): Promise<LlmImageAttachment> {
  if (!file.type.startsWith('image/')) throw new Error('Only images are supported');
  if (file.size > 12 * 1024 * 1024) throw new Error(`${file.name}: image exceeds 12MB`);
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve({ name: file.name, url: String(reader.result || '') });
    reader.onerror = () => reject(reader.error || new Error(`Cannot read ${file.name}`));
    reader.readAsDataURL(file);
  });
}

async function addImages(files: File[]) {
  for (const file of files) {
    if (attachments.value.length >= 4) {
      toast.warning('At most four images per message');
      break;
    }
    try {
      attachments.value.push(await readImage(file));
    } catch (error) {
      toast.error(error instanceof Error ? error.message : String(error));
    }
  }
}

function onFiles(event: Event) {
  const input = event.target as HTMLInputElement;
  void addImages(Array.from(input.files || []));
  input.value = '';
}

function onDrop(event: DragEvent) {
  void addImages(Array.from(event.dataTransfer?.files || []));
}

function onPaste(event: ClipboardEvent) {
  const files = Array.from(event.clipboardData?.files || []);
  if (files.length) {
    event.preventDefault();
    void addImages(files);
  }
}

async function scrollToBottom() {
  await nextTick();
  scrollAnchor.value?.scrollIntoView({ block: 'end' });
}

onMounted(async () => {
  try {
    const [, models] = await Promise.all([registryStore.load(), llmClient.listModels()]);
    installedModels.value = models.map((model) => model.id);
  } catch (error) {
    toast.error(error instanceof Error ? error.message : String(error));
  }
  await load();
  active.value = history.value[0] || null;
  if (!active.value) await createChat();
  if (active.value && !installedModels.value.includes(active.value.model)) {
    active.value.model = installedModels.value[0] || '';
  }
});

onBeforeUnmount(() => {
  controller?.abort();
});
</script>

<style scoped>
.llm-page { height: 100%; overflow: hidden; }
.llm-page__history { display: flex; flex-direction: column; gap: 4px; margin-top: 14px; overflow-y: auto; }
.llm-page__history-row { display: flex; align-items: center; gap: 4px; padding: 4px; border-radius: 9px; color: var(--dq-label-secondary); background: transparent; }
.llm-page__history-row:hover, .llm-page__history-row.is-active { color: var(--dq-label-primary); background: var(--dq-fill-secondary); }
.llm-page__history-select { display: flex; flex: 1; flex-direction: column; gap: 4px; min-width: 0; padding: 5px 6px; border: 0; color: inherit; background: transparent; text-align: left; cursor: pointer; }
.llm-page__history-delete { flex-shrink: 0; }
.llm-page__history-title { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: var(--dq-font-size-body); }
.llm-page__history-model { overflow: hidden; color: var(--dq-label-tertiary); font-size: var(--dq-font-size-caption); text-overflow: ellipsis; white-space: nowrap; }
.llm-page__sidebar-footer { display: flex; flex-direction: column; align-items: flex-start; gap: 8px; }
.llm-page__main { display: flex; flex-direction: column; min-width: 0; height: 100%; padding: 4px 0 0; overflow: hidden; }
.llm-page__model-controls { display: flex; align-items: center; gap: 8px; min-width: 0; }
.llm-page__model-controls :deep(.studio-model-field__select) { min-width: 210px; }
.llm-page__effort { min-width: 96px; }
.llm-page__messages { flex: 1; min-height: 0; padding: 20px clamp(16px, 4vw, 64px); overflow-y: auto; }
.llm-page__empty { display: grid; height: 100%; place-items: center; }
.llm-message { max-width: 860px; margin: 0 auto 24px; }
.llm-message--user { display: flex; flex-direction: column; align-items: flex-end; }
.llm-message__role { display: flex; align-items: center; gap: 8px; margin-bottom: 6px; color: var(--dq-label-tertiary); font-size: var(--dq-font-size-caption); }
.llm-message--user .llm-message__role { justify-content: flex-end; }
.llm-message__text { max-width: 100%; padding: 11px 14px; border-radius: 12px; color: var(--dq-label-primary); background: var(--dq-fill-secondary); font-size: var(--dq-font-size-body); line-height: 1.65; white-space: pre-wrap; overflow-wrap: anywhere; }
.llm-message--assistant .llm-message__text { padding: 0; background: transparent; }
.llm-message__text--reasoning { margin-top: 8px; color: var(--dq-label-secondary); background: var(--dq-fill-tertiary); font-size: var(--dq-font-size-caption); }
.llm-message__reasoning { margin-bottom: 10px; color: var(--dq-label-tertiary); font-size: var(--dq-font-size-caption); }
.llm-message__reasoning summary { cursor: pointer; user-select: none; }
.llm-message__images { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 8px; }
.llm-message__image { width: min(240px, 42vw); max-height: 240px; border: 1px solid var(--dq-border-subtle); border-radius: 10px; object-fit: contain; }
.llm-message__actions { display: flex; align-items: center; gap: 4px; margin-top: 5px; }
.llm-message__error { max-width: 720px; color: var(--dq-danger); font-size: var(--dq-font-size-caption); white-space: pre-wrap; }
.llm-message__thinking { color: var(--dq-label-tertiary); font-size: var(--dq-font-size-caption); }
.llm-message__editing { width: min(720px, 100%); }
.llm-composer { flex-shrink: 0; margin: 0 clamp(16px, 4vw, 64px) 18px; padding: 12px; border: 1px solid var(--dq-border); border-radius: 14px; background: var(--dq-bg-elevated); box-shadow: var(--dq-shadow-sm); }
.llm-composer__attachments { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 8px; }
.llm-composer__attachment { position: relative; }
.llm-composer__attachment img { width: 72px; height: 72px; border-radius: 8px; object-fit: cover; }
.llm-composer__attachment :deep(.dq-icon-button) { position: absolute; top: -6px; right: -6px; border-radius: 50%; background: var(--dq-bg-elevated); }
.llm-composer__warning { margin: 0 0 8px; color: var(--dq-warning); font-size: var(--dq-font-size-caption); }
.llm-composer__bottom { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-top: 8px; }
.llm-composer__tools { display: flex; align-items: center; gap: 8px; min-width: 0; }
.llm-composer__hint { color: var(--dq-label-tertiary); font-size: var(--dq-font-size-caption); }
.llm-settings { display: flex; flex-direction: column; gap: 16px; }
@media (max-width: 900px) {
  .llm-page__model-controls { flex-direction: column; align-items: stretch; }
  .llm-page__model-controls :deep(.studio-model-field__select) { min-width: 150px; }
  .llm-composer__hint { display: none; }
}
</style>
