import { DQ_STORAGE, getItem } from '@/utils/storage';

export type LlmRole = 'system' | 'user' | 'assistant';
export type ReasoningEffort = 'off' | 'low' | 'medium' | 'high';

export type LlmContentPart =
  | { type: 'text'; text: string }
  | { type: 'image_url'; image_url: { url: string } };

export interface LlmMessage {
  role: LlmRole;
  content: string | LlmContentPart[];
  reasoning_content?: string;
}

export interface LlmChatParams {
  temperature: number;
  top_p: number;
  top_k: number;
  max_tokens: number;
  seed: number;
  presence_penalty: number;
  reasoning_effort: ReasoningEffort;
}

export interface LlmChatRequest extends LlmChatParams {
  model: string;
  messages: LlmMessage[];
  stream?: boolean;
  stream_options?: { include_usage: boolean };
}

export interface LlmUsage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
}

export interface LlmModel {
  id: string;
  object: 'model';
  created: number;
  owned_by: string;
}

export interface LlmDone {
  finishReason: string;
  usage: LlmUsage | null;
}

export interface LlmStreamHandlers {
  onReasoning?: (text: string) => void;
  onContent?: (text: string) => void;
  onFinish?: (reason: string) => void;
  onUsage?: (usage: LlmUsage) => void;
}

function headers(): Record<string, string> {
  const result: Record<string, string> = { 'Content-Type': 'application/json' };
  const key = (getItem(DQ_STORAGE.HTTP_API_KEY) || '').trim();
  if (key) result.Authorization = `Bearer ${key}`;
  return result;
}

async function errorFromResponse(response: Response): Promise<Error> {
  let message = `LLM request failed (${response.status})`;
  try {
    const body = await response.json() as { error?: { message?: string }; detail?: string };
    message = body.error?.message || body.detail || message;
  } catch {
    // Keep the HTTP status when the upstream did not return OpenAI JSON.
  }
  return new Error(message);
}

export class LlmClient {
  constructor(private readonly baseUrl = '') {}

  async listModels(signal?: AbortSignal): Promise<LlmModel[]> {
    const response = await fetch(`${this.baseUrl}/v1/models`, {
      headers: headers(),
      signal,
    });
    if (!response.ok) throw await errorFromResponse(response);
    const body = await response.json() as { data?: LlmModel[] };
    return body.data || [];
  }

  async chatCompletion(request: LlmChatRequest, signal?: AbortSignal): Promise<Record<string, unknown>> {
    const response = await fetch(`${this.baseUrl}/v1/chat/completions`, {
      method: 'POST',
      headers: headers(),
      body: JSON.stringify({ ...request, stream: false }),
      signal,
    });
    if (!response.ok) throw await errorFromResponse(response);
    return response.json() as Promise<Record<string, unknown>>;
  }

  async streamChatCompletion(
    request: LlmChatRequest,
    handlers: LlmStreamHandlers,
    signal?: AbortSignal,
  ): Promise<LlmDone> {
    const response = await fetch(`${this.baseUrl}/v1/chat/completions`, {
      method: 'POST',
      headers: headers(),
      body: JSON.stringify({
        ...request,
        stream: true,
        stream_options: { include_usage: true },
      }),
      signal,
    });
    if (!response.ok) throw await errorFromResponse(response);
    if (!response.body) throw new Error('LLM stream has no response body');
    return consumeChatCompletionStream(response.body, handlers);
  }
}

export async function consumeChatCompletionStream(
  stream: ReadableStream<Uint8Array>,
  handlers: LlmStreamHandlers,
): Promise<LlmDone> {
  const reader = stream.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let finishReason = 'stop';
  let usage: LlmUsage | null = null;

  const consumeEvent = (raw: string) => {
    const lines = raw.split(/\r?\n/);
    const data = lines
      .filter((line) => line.startsWith('data:'))
      .map((line) => line.slice(5).trimStart())
      .join('\n');
    if (!data || data === '[DONE]') return;
    const payload = JSON.parse(data) as {
      error?: { message?: string };
      choices?: Array<{ delta?: { reasoning_content?: string; content?: string }; finish_reason?: string | null }>;
      usage?: LlmUsage | null;
    };
    if (payload.error) throw new Error(payload.error.message || 'LLM stream failed');
    for (const choice of payload.choices || []) {
      if (choice.delta?.reasoning_content) handlers.onReasoning?.(choice.delta.reasoning_content);
      if (choice.delta?.content) handlers.onContent?.(choice.delta.content);
      if (choice.finish_reason) finishReason = choice.finish_reason;
    }
    if (payload.usage) usage = payload.usage;
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let boundary = buffer.indexOf('\n\n');
    while (boundary >= 0) {
      const event = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      consumeEvent(event.replace(/\r\n/g, '\n'));
      boundary = buffer.indexOf('\n\n');
    }
  }
  buffer += decoder.decode();
  if (buffer.trim()) consumeEvent(buffer);
  return { finishReason, usage };
}

export const llmClient = new LlmClient();
