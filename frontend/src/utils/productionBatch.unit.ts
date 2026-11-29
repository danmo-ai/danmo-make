const assert = {
  equal(actual: unknown, expected: unknown) {
    if (actual !== expected) throw new Error(`${String(actual)} !== ${String(expected)}`);
  },
  deepEqual(actual: unknown, expected: unknown) {
    if (JSON.stringify(actual) !== JSON.stringify(expected)) throw new Error('deep equality failed');
  },
  throws(fn: () => unknown, pattern: RegExp) {
    let error: unknown = null;
    try { fn(); } catch (reason) { error = reason; }
    if (!error || !pattern.test(error instanceof Error ? error.message : String(error))) {
      throw new Error(`expected error matching ${pattern}`);
    }
  },
};
import {
  aggregateBatchProgress,
  buildImageBatchPreview,
  normalizeBatchPrompts,
  seedForBatchEntry,
} from './productionBatch';

assert.deepEqual(normalizeBatchPrompts(' first \n\n second\r\nthird '), ['first', 'second', 'third']);
assert.equal(seedForBatchEntry(41, 2, 'increment'), 43);
assert.equal(seedForBatchEntry(41, 2, 'fixed'), 41);
assert.equal(seedForBatchEntry(41, 2, 'random'), null);
assert.throws(() => seedForBatchEntry(Number.MAX_SAFE_INTEGER, 1, 'increment'), /overflow/);

const preview = buildImageBatchPreview('red apple\nblue apple', 2, 100, 'increment');
assert.equal(preview.totalOutputs, 4);
assert.deepEqual(preview.entries.map((entry) => entry.seed), [100, 101]);
assert.deepEqual(preview.entries.map((entry) => entry.n), [2, 2]);
assert.throws(() => buildImageBatchPreview(Array.from({ length: 51 }, (_, i) => `p${i}`).join('\n'), 2, 1, 'increment'), /100 outputs/);
assert.equal(aggregateBatchProgress([]), 0);
assert.equal(aggregateBatchProgress([0, 0.5, 1, 2]), 0.625);

console.log('production batch unit tests passed');
