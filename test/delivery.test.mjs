import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdtemp, mkdir, readFile, readdir, rm, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { gunzipSync } from 'node:zlib';

const runtime = fileURLToPath(new URL('../traceroot.mjs', import.meta.url));
const created_at = '2026-12-06T18:00:00Z';
const prompt = {
  step_index: 0, source: 'USER_EXPLICIT', type: 'USER_INPUT', status: 'DONE', created_at, content: 'delivery check',
};
const model = (step_index) => ({
  step_index, source: 'MODEL', type: 'PLANNER_RESPONSE', status: 'DONE', created_at,
  model: 'fixture-model', content: 'done', input_tokens: 1, output_tokens: 1,
});

function* protobufFields(bytes) {
  let offset = 0;
  function varint() {
    let value = 0;
    let scale = 1;
    for (;;) {
      assert.ok(offset < bytes.length, 'protobuf varint is truncated');
      const next = bytes[offset++];
      value += (next & 127) * scale;
      if (next < 128) return value;
      scale *= 128;
    }
  }
  while (offset < bytes.length) {
    const tag = varint();
    const field = Math.floor(tag / 8);
    const type = tag % 8;
    if (type === 0) {
      yield [field, varint()];
    } else {
      assert.ok(type === 1 || type === 2, 'unexpected wire type');
      const size = type === 1 ? 8 : varint();
      assert.ok(offset + size <= bytes.length, 'protobuf field is truncated');
      yield [field, bytes.subarray(offset, offset + size)];
      offset += size;
    }
  }
}

function entries(bytes, number) {
  return [...protobufFields(bytes)].filter(([field]) => field === number).map(([, value]) => value);
}

function decodedSpans(request) {
  // ExportTraceServiceRequest.resource_spans > ResourceSpans.scope_spans > ScopeSpans.spans
  return entries(request, 1).flatMap((resource) =>
    entries(resource, 2).flatMap((scope) => entries(scope, 2).map((span) => ({
      traceId: entries(span, 1)[0].toString('hex'),
      id: entries(span, 2)[0].toString('hex'),
      parentId: entries(span, 4)[0]?.toString('hex'),
    }))));
}

async function fixture(t, rows) {
  const cwd = await mkdtemp(join(tmpdir(), 'traceroot-delivery-'));
  t.after(() => rm(cwd, { recursive: true, force: true }));
  const transcriptPath = join(cwd, 'transcript_full.jsonl');
  await writeFile(transcriptPath, rows.map((row) => JSON.stringify(row)).join('\n'));

  const batches = [];
  const server = createServer(async (req, res) => {
    const chunks = [];
    for await (const chunk of req) chunks.push(chunk);
    const body = gunzipSync(Buffer.concat(chunks));
    batches.push({ spans: decodedSpans(body), body });
    res.end();
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  t.after(() => new Promise((resolve) => server.close(resolve)));
  const env = {
    ...process.env, HOME: cwd, USERPROFILE: cwd, TRACE_TO_TRACEROOT: '1',
    TRACEROOT_ANTIGRAVITY_API_KEY: 'delivery-fixture',
    TRACEROOT_ANTIGRAVITY_HOST_URL: `http://127.0.0.1:${server.address().port}`,
    TRACEROOT_ANTIGRAVITY_MAX_REQUEST_BYTES: String(12 * 1024 * 1024),
    TRACEROOT_ANTIGRAVITY_FAIL_ON_ERROR: '1',
  };

  const invoke = async (hookEventName) => {
    const child = spawn(process.execPath, [runtime], { env, stdio: ['pipe', 'pipe', 'pipe'] });
    let output = '';
    let errors = '';
    child.stdout.setEncoding('utf8').on('data', (chunk) => { output += chunk; });
    child.stderr.setEncoding('utf8').on('data', (chunk) => { errors += chunk; });
    child.stdin.end(JSON.stringify({
      cwd, transcriptPath, conversationId: 'delivery-check', hookEventName,
      terminationReason: 'NO_TOOL_CALL', lastUserInput: prompt.content,
    }));
    const [code] = await once(child, 'close');
    assert.equal(code, 0, errors);
    assert.deepEqual(JSON.parse(output), {});
  };

  return { batches, transcriptPath, invoke };
}

test('an upload splits at 1,024 spans and keeps every span and its parent identity', async (t) => {
  const { batches, invoke } = await fixture(t, [prompt, ...Array.from({ length: 1025 }, (_, index) => model(index + 1))]);
  await invoke('PostToolUse');
  assert.deepEqual(batches.map(({ spans }) => spans.length), [1024, 1]);
  const children = batches.flatMap(({ spans }) => spans);
  assert.equal(new Set(children.map(({ id }) => id)).size, 1025);
  assert.equal(new Set(children.map(({ traceId }) => traceId)).size, 1);
  assert.equal(new Set(children.map(({ parentId }) => parentId)).size, 1);
  assert.ok(children[0].parentId);

  await invoke('Stop');
  const lastBatch = batches.at(-1).spans;
  assert.equal(batches.length, 3);
  assert.equal(lastBatch.length, 1);
  assert.equal(lastBatch[0].id, children[0].parentId);
  assert.equal(lastBatch[0].traceId, children[0].traceId);
});

test('a Stop handed off after lock contention is delivered by the detached process', { timeout: 25_000 }, async (t) => {
  const { batches, transcriptPath, invoke } = await fixture(t, [prompt, model(1)]);
  const lock = transcriptPath + '.traceroot-lock';
  const pending = transcriptPath + '.traceroot-pending';
  await mkdir(lock);
  await writeFile(join(lock, `${process.pid}.fixture-owner`), '');

  try {
    await invoke('Stop');
    assert.equal(batches.length, 0, 'the hook must leave delivery to the lock holder or drainer');
    assert.equal((await readdir(pending)).length, 1);
  } finally {
    await rm(lock, { recursive: true, force: true });
  }

  const expires = Date.now() + 8000;
  while (Date.now() < expires) {
    if (batches.length && (await readdir(pending)).length === 0) break;
    await delay(50);
  }
  assert.equal(batches.length, 1);
  assert.equal(batches[0].spans.filter(({ parentId }) => !parentId).length, 1);
  assert.match(batches[0].body.toString('utf8'), /NO_TOOL_CALL/);
  const state = JSON.parse(await readFile(transcriptPath + '.traceroot-sent.json', 'utf8'));
  assert.equal(state.sent.length, 1);
  assert.deepEqual(await readdir(pending), []);
});
