import { consumeChatCompletionStream } from './llmClient';

function assert(value: unknown, message: string) {
  if (!value) throw new Error(message);
}

function streamChunks(chunks: string[]): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder();
  return new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(encoder.encode(chunk));
      controller.close();
    },
  });
}

const reasoning: string[] = [];
const content: string[] = [];
const done = await consumeChatCompletionStream(
  streamChunks([
    'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"qwen",',
    '"choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}],"usage":null}\n\n',
    'data: {"choices":[{"index":0,"delta":{"reasoning_content":"think"},"finish_reason":null}],"usage":null}\n',
    '\ndata: {"choices":[{"index":0,"delta":{"content":"hello"},"finish_reason":null}],"usage":null}\n\n',
    'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":null}\n\n',
    'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}\n\n',
    'data: [DONE]\n\n',
  ]),
  {
    onReasoning: (text) => reasoning.push(text),
    onContent: (text) => content.push(text),
  },
);
assert(JSON.stringify(reasoning) === JSON.stringify(['think']), 'reasoning deltas');
assert(JSON.stringify(content) === JSON.stringify(['hello']), 'content deltas');
assert(done.finishReason === 'stop', 'finish reason');
assert(done.usage?.total_tokens === 5, 'usage');

let rejected = false;
try {
  await consumeChatCompletionStream(
    streamChunks(['data: {"error":{"message":"bad model"}}\n\n']),
    {},
  );
} catch (error) {
  rejected = error instanceof Error && error.message.includes('bad model');
}
assert(rejected, 'stream error');

console.log('llmClient.unit: ok');
