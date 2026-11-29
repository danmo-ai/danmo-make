import { ref } from 'vue';
import type { LlmChatParams, LlmMessage, LlmUsage } from '@/utils/llmClient';

export interface LlmImageAttachment {
  name: string;
  url: string;
}

export interface LlmConversationMessage extends LlmMessage {
  id: string;
  attachments?: LlmImageAttachment[];
  status?: 'streaming' | 'done' | 'cancelled' | 'error';
  error?: string;
  finishReason?: string;
  usage?: LlmUsage;
}

export interface LlmConversation {
  id: string;
  title: string;
  model: string;
  messages: LlmConversationMessage[];
  params: LlmChatParams;
  systemPrompt: string;
  createdAt: number;
  updatedAt: number;
}

const DB_NAME = 'danmo-llm-chat';
const STORE_NAME = 'conversations';
const conversations = ref<LlmConversation[]>([]);
const loaded = ref(false);

function openDatabase(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, 1);
    request.onupgradeneeded = () => {
      const db = request.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME, { keyPath: 'id' });
      }
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error || new Error('cannot open chat history'));
  });
}

async function withStore<T>(
  mode: IDBTransactionMode,
  action: (store: IDBObjectStore) => IDBRequest<T>,
): Promise<T> {
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const transaction = db.transaction(STORE_NAME, mode);
    const request = action(transaction.objectStore(STORE_NAME));
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error || new Error('chat history request failed'));
    transaction.oncomplete = () => db.close();
    transaction.onerror = () => reject(transaction.error || new Error('chat history transaction failed'));
  });
}

export function useLlmConversations() {
  async function load() {
    if (loaded.value) return;
    const rows = await withStore('readonly', (store) => store.getAll() as IDBRequest<LlmConversation[]>);
    conversations.value = rows.sort((a, b) => b.updatedAt - a.updatedAt);
    loaded.value = true;
  }

  async function save(conversation: LlmConversation) {
    conversation.updatedAt = Date.now();
    const snapshot = JSON.parse(JSON.stringify(conversation)) as LlmConversation;
    await withStore('readwrite', (store) => store.put(snapshot) as IDBRequest<IDBValidKey>);
    const index = conversations.value.findIndex((row) => row.id === conversation.id);
    if (index >= 0) conversations.value[index] = conversation;
    else conversations.value.unshift(conversation);
    conversations.value.sort((a, b) => b.updatedAt - a.updatedAt);
  }

  async function remove(id: string) {
    await withStore('readwrite', (store) => store.delete(id) as unknown as IDBRequest<undefined>);
    conversations.value = conversations.value.filter((row) => row.id !== id);
  }

  return { conversations, loaded, load, save, remove };
}
