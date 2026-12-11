import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ingestShiftRecords } from './ingest.js';
import { loadHandover, searchBlackBox } from './query.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

test('ingests all 7 shift records and persists handover.json and handover.md', () => {
  const h = ingestShiftRecords();
  assert.equal(h.ingestedFiles.length, 7);
  assert.ok(fs.existsSync(path.join(__dirname, 'handover.json')));
  assert.ok(fs.existsSync(path.join(__dirname, 'handover.md')));
});

test('repeated ingestion is idempotent without duplicates', () => {
  const h1 = ingestShiftRecords();
  const h2 = ingestShiftRecords();
  assert.deepEqual(h1, h2);
});

test('persisted store loads cleanly and retrieves contradictions and facts', () => {
  const loaded = loadHandover();
  assert.equal(loaded.verifiedFacts.length, 6);
  assert.equal(loaded.outdatedOrContradicted.length, 3);

  const speedRes = searchBlackBox('speedScale', loaded);
  assert.ok(speedRes.totalMatches >= 2);
  assert.ok(speedRes.outdatedOrContradicted.some((c) => c.id === 'CONTRA-02'));

  const slipRes = searchBlackBox('GRIPPER_SLIP_FAULT', loaded);
  assert.ok(slipRes.verifiedFacts.some((f) => f.id === 'FACT-06'));

  const emptyRes = searchBlackBox('', loaded);
  assert.equal(emptyRes.totalMatches, 0);
});
