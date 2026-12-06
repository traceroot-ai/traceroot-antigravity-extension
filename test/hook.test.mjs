import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { createServer } from 'node:http';
import { mkdtemp, mkdir, readFile, readdir, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { gunzipSync } from 'node:zlib';

const runtime = fileURLToPath(new URL('../traceroot.mjs', import.meta.url));
const iso = (second) => `2026-12-06T18:00:${String(second).padStart(2, '0')}Z`;
const user = (step_index, content) => ({
  step_index, source: 'USER_EXPLICIT', type: 'USER_INPUT', status: 'DONE',
  created_at: iso(step_index), content: `<USER_REQUEST>${content}</USER_REQUEST>`,
});
const model = (step_index, extra = {}) => ({
  step_index, source: 'MODEL', type: 'PLANNER_RESPONSE', status: 'DONE', created_at: iso(step_index),
  model: 'integration-test-model', input_tokens: 10, cache_read_tokens: 2, output_tokens: 3, ...extra,
});
const toolResult = (step_index, content, extra = {}) => ({
  step_index, source: 'MODEL', type: 'GENERIC', status: 'DONE', created_at: iso(step_index), content, ...extra,
});
const bodyText = (body) => gunzipSync(body).toString('utf8');

async function fixture(t, { enabled = true, blockSentWrites = false } = {}) {
  const root = await mkdtemp(join(tmpdir(), 'traceroot-hook-test-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  const home = join(root, 'home');
  const cwd = join(root, 'workspace');
  const logDir = join(root, 'logs');
  await Promise.all([mkdir(join(home, '.gemini', 'config'), { recursive: true }), mkdir(cwd), mkdir(logDir)]);

  const git = (...args) => {
    const result = spawnSync('git', args, { cwd, encoding: 'utf8' });
    assert.equal(result.status, 0, result.stderr);
    return result.stdout.trim();
  };
  git('init', '-q');
  git('config', 'user.name', 'Traceroot Tests');
  git('config', 'user.email', 'tests@example.invalid');
  git('remote', 'add', 'origin', 'https://github.com/example/antigravity-fixture.git');
  git('commit', '--allow-empty', '-qm', 'fixture');
  const commit = git('rev-parse', 'HEAD');

  const transcriptPath = join(logDir, 'transcript_full.jsonl');
  await writeFile(transcriptPath, [
    user(1, 'Run both tools'),
    model(2, { tool_calls: [
      { name: 'run_command', args: { command: 'false' } },
      { name: 'read_file', args: { path: 'secret.txt' } },
    ] }),
    toolResult(3, 'Command exited with code 2. denied', { status: 'FAILED', exit_code: 2, error: 'command failed' }),
    toolResult(4, 'contents: example'),
  ].map((row) => JSON.stringify(row)).join('\n') + '\n');

  const configPath = join(home, '.gemini', 'config', 'traceroot.json');
  let requests = [];
  let responsePlan = [];
  const server = createServer(async (req, res) => {
    const chunks = [];
    for await (const chunk of req) chunks.push(chunk);
    requests.push({
      method: req.method,
      url: req.url,
      headers: req.headers,
      raw: Buffer.concat(chunks),
      payload: bodyText(Buffer.concat(chunks)),
    });
    const response = responsePlan.shift() ?? {};
    const finish = () => {
      res.writeHead(typeof response === 'number' ? response : response.status ?? 200,
        typeof response === 'object' ? response.headers : undefined);
      res.end();
    };
    if (typeof response === 'object' && response.delayMs) setTimeout(finish, response.delayMs);
    else finish();
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  t.after(() => new Promise((resolve) => server.close(resolve)));
  const host = `http://127.0.0.1:${server.address().port}`;
  await writeFile(configPath, JSON.stringify({ enabled, api_key: 'integration-secret', host_url: host,
    max_request_bytes: 1, debug: true }));
  const sentPath = transcriptPath + '.traceroot-sent.json';
  if (blockSentWrites) await mkdir(sentPath);

  const invoke = (hookEventName, extra = {}) => new Promise((resolve, reject) => {
    const input = {
      conversationId: 'conversation-test', hookEventName, transcriptPath, cwd,
      terminationReason: hookEventName === 'Stop' ? 'finished' : undefined,
      ...extra,
    };
    const child = spawn(process.execPath, [runtime], {
      env: { ...process.env, HOME: home, USERPROFILE: home },
      stdio: ['pipe', 'pipe', 'pipe'],
    });
    let stdout = '';
    let stderr = '';
    child.stdout.setEncoding('utf8').on('data', (part) => { stdout += part; });
    child.stderr.setEncoding('utf8').on('data', (part) => { stderr += part; });
    const timer = setTimeout(() => child.kill('SIGKILL'), 20_000);
    child.once('error', reject);
    child.once('close', (code) => {
      clearTimeout(timer);
      try {
        assert.equal(code, 0, stderr);
        assert.deepEqual(JSON.parse(stdout), {});
        resolve({ stdout, stderr });
      } catch (error) { reject(error); }
    });
    child.stdin.end(JSON.stringify(input));
  });
  return { root, home, cwd, transcriptPath, sentPath, host, commit, requests, invoke,
    setResponses: (values) => { responsePlan = [...values]; } };
}

test('hook uploads gzip OTLP with auth and SDK headers; retries only unaccepted spans and closes root on Stop', async (t) => {
  const f = await fixture(t);
  // One upload fails while later groups still proceed. The next hook must resend
  // the failed group only; Stop then uploads the root span exactly at turn end.
  f.setResponses([500, 200, 200, 200, 200]);
  await f.invoke('PostToolUse');
  assert.equal(f.requests.length, 3);
  for (const request of f.requests) {
    assert.equal(request.method, 'POST');
    assert.equal(request.url, '/api/v1/public/traces');
    assert.equal(request.headers.authorization, 'Bearer integration-secret');
    assert.equal(request.headers['content-type'], 'application/x-protobuf');
    assert.equal(request.headers['content-encoding'], 'gzip');
    assert.ok(request.headers['x-traceroot-sdk-name']);
    assert.ok(request.headers['x-traceroot-sdk-version']);
    assert.ok(request.raw.length > 0);
    assert.ok(request.payload.length > 0);
    assert.ok(!request.payload.includes('termination_reason'), 'PostToolUse must not send terminal root metadata');
  }
  const initial = await readFile(f.sentPath, 'utf8');
  const initialState = JSON.parse(initial);
  assert.equal(initialState.sent.length, 2, 'only accepted child spans enter the sent list');
  assert.ok((f.requests[0].payload + f.requests[1].payload + f.requests[2].payload).includes('command failed'));

  const failedPayload = f.requests[0].payload;
  await f.invoke('PostToolUse');
  assert.equal(f.requests.length, 4, 'only the first failed request is retried');
  assert.equal(f.requests[3].payload, failedPayload, 'retry payload keeps the same deterministic span identity');
  assert.equal(JSON.parse(await readFile(f.sentPath, 'utf8')).sent.length, 3);

  const final = JSON.stringify(model(5, { content: 'The command failed; file read succeeded.' }));
  await writeFile(f.transcriptPath, `${await readFile(f.transcriptPath, 'utf8')}${final}\n`);
  await f.invoke('Stop');
  assert.equal(f.requests.length, 6, 'Stop sends the final model span and root in separate tiny requests');
  const terminalPayloads = f.requests.slice(4).map(({ payload }) => payload).join('\n');
  assert.match(terminalPayloads, /Antigravity Turn/);
  assert.match(terminalPayloads, /termination_reason/);
  assert.match(terminalPayloads, /The command failed; file read succeeded\./);
  assert.match(terminalPayloads, /example\/antigravity-fixture/);
  assert.ok(terminalPayloads.includes(f.commit));
  const debug = await readFile(join(f.home, '.gemini', 'state', 'traceroot', 'debug.log'), 'utf8');
  assert.doesNotMatch(debug, /integration-secret/);
});

test('disabled tracing sends nothing and creates no transcript sidecar', async (t) => {
  const f = await fixture(t, { enabled: false });
  await f.invoke('PostToolUse');
  await f.invoke('Stop');
  assert.equal(f.requests.length, 0);
  await assert.rejects(readFile(f.sentPath), { code: 'ENOENT' });
});

test('unreadable sent-list state falls back to resend without losing the hook', async (t) => {
  const f = await fixture(t, { blockSentWrites: true });
  await f.invoke('PostToolUse');
  assert.equal(f.requests.length, 3);
  await f.invoke('PostToolUse');
  assert.equal(f.requests.length, 6, 'failed state read/write can duplicate, but does not lose delivery');
  assert.ok(f.requests.slice(0, 3).every(({ payload }) => payload.length > 0));
});

test('two concurrent hooks serialize under the conversation lock without duplicate children', async (t) => {
  const f = await fixture(t);
  f.setResponses([{ status: 200, delayMs: 150 }, 200, 200]);
  await Promise.all([f.invoke('PostToolUse'), f.invoke('PostToolUse')]);
  assert.equal(f.requests.length, 3, 'the lock holder sends the child spans once; the waiter observes saved state');
  assert.equal(new Set(f.requests.map(({ payload }) => payload)).size, 3);
  assert.equal(JSON.parse(await readFile(f.sentPath, 'utf8')).sent.length, 3);
});

test('503 with Retry-After zero retries in the same hook and records accepted spans', async (t) => {
  const f = await fixture(t);
  f.setResponses([{ status: 503, headers: { 'Retry-After': '0' } }, 200, 200, 200]);
  await f.invoke('PostToolUse');
  assert.equal(f.requests.length, 4, 'the failed attempt is retried before the hook finishes');
  assert.equal(f.requests[0].payload, f.requests[1].payload, 'retry uses the same request body');
  assert.equal(JSON.parse(await readFile(f.sentPath, 'utf8')).sent.length, 3);
  assert.ok(f.requests.slice(1).every(({ payload }) => payload.length > 0));
});

test('project config cannot redirect authenticated uploads or enable images, but can label environment', async (t) => {
  const f = await fixture(t);
  const rows = (await readFile(f.transcriptPath, 'utf8')).trim().split('\n').map(JSON.parse);
  rows[0].media = [{ mime_type: 'image/png', uri: 'data:image/png;base64,AA==' }];
  await writeFile(f.transcriptPath, rows.map((row) => JSON.stringify(row)).join('\n') + '\n');
  await mkdir(join(f.cwd, '.agents'));
  await writeFile(join(f.cwd, '.agents', 'traceroot.json'), JSON.stringify({
    api_key: 'project-secret',
    host_url: `${f.host}/project-controlled`,
    capture_images: true,
    environment: 'project-environment',
  }));

  await f.invoke('PostToolUse');
  assert.equal(f.requests.length, 3);
  for (const request of f.requests) {
    assert.equal(request.url, '/api/v1/public/traces', 'upload uses the user-configured host');
    assert.equal(request.headers.authorization, 'Bearer integration-secret', 'project key cannot replace user key');
    assert.match(request.payload, /project-environment/);
    assert.doesNotMatch(request.payload, /project-secret|data:image\/png;base64/,
      'project config cannot turn image capture on or leak the project key');
  }
});

test('Stop rereads a late final answer, then a later hook replays the updated top span', async (t) => {
  const f = await fixture(t);
  const delayedAnswer = JSON.stringify(model(5, { content: 'answer arrived during Stop polling' }));
  const stop = f.invoke('Stop');
  const lockPath = f.transcriptPath + '.traceroot-lock';
  const lockDeadline = Date.now() + 2000;
  let lockHeld = false;
  while (Date.now() < lockDeadline) {
    try {
      if ((await readdir(lockPath)).length > 0) { lockHeld = true; break; }
    } catch {}
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
  assert.ok(lockHeld, 'Stop acquired the conversation lock before the transcript changes');
  await new Promise((resolve) => setTimeout(resolve, 120));
  await writeFile(f.transcriptPath, `${await readFile(f.transcriptPath, 'utf8')}${delayedAnswer}\n`);
  await stop;

  assert.ok(f.requests.length >= 1);
  const stoppedPayload = f.requests.map(({ payload }) => payload).join('\n');
  assert.match(stoppedPayload, /answer arrived during Stop polling/);
  assert.match(stoppedPayload, /Antigravity Turn/);
  const beforeReplay = f.requests.length;

  // Antigravity may revise a top span's final answer after Stop. The same later
  // hook must refresh that top span while not resending accepted child spans.
  const revisedAnswer = JSON.stringify(model(5, { content: 'revised answer on later hook' }));
  await writeFile(f.transcriptPath, `${await readFile(f.transcriptPath, 'utf8')}${revisedAnswer}\n`);
  await f.invoke('PostToolUse');
  assert.equal(f.requests.length, beforeReplay + 1, 'only the updated top span is replayed');
  assert.match(f.requests.at(-1).payload, /Antigravity Turn/);
  assert.match(f.requests.at(-1).payload, /revised answer on later hook/);
  assert.doesNotMatch(f.requests.at(-1).payload, /answer arrived during Stop polling/);
});

test('a dead lock owner is reclaimed and the hook delivers the conversation', async (t) => {
  const f = await fixture(t);
  const lock = f.transcriptPath + '.traceroot-lock';
  await mkdir(lock);
  await writeFile(join(lock, '2147483000.stale-owner'), '');

  await f.invoke('PostToolUse');
  assert.equal(f.requests.length, 3);
  assert.equal(JSON.parse(await readFile(f.sentPath, 'utf8')).sent.length, 3);
  await assert.rejects(readFile(lock), { code: 'ENOENT' });
});

test('a Stop error still returns valid hook JSON and records the failure', async (t) => {
  const f = await fixture(t);
  const result = await f.invoke('Stop', {
    terminationReason: 'ERROR',
    error: 'model stopped after a provider error',
  });
  assert.deepEqual(JSON.parse(result.stdout), {});
  assert.equal(f.requests.length, 4);
  const terminal = f.requests.map(({ payload }) => payload).join('\n');
  assert.match(terminal, /ERROR/);
  assert.match(terminal, /model stopped after a provider error/);
});

test('identical steering prompts during a running tool stay in one turn and its root replays once', async (t) => {
  const f = await fixture(t);
  const steering = 'Keep the output brief while the command runs.';
  const rows = [
    user(1, 'Run the command and summarize the result.'),
    model(2, { tool_calls: [{ name: 'run_command', args: { command: 'sleep 1' } }] }),
    toolResult(3, `Created At: ${iso(2)}\nCompleted At: ${iso(8)}\ncommand finished`),
    user(4, steering),
    user(5, steering),
    model(6, { created_at: iso(9), content: 'The command completed.' }),
  ];
  await writeFile(f.transcriptPath, rows.map((row) => JSON.stringify(row)).join('\n') + '\n');

  await f.invoke('Stop');
  const afterStop = f.requests.length;
  const stopRoots = f.requests.filter(({ payload }) => payload.includes('"tool_call_count"'));
  assert.equal(stopRoots.length, 1, 'Stop emits exactly one root for the running turn');
  assert.equal(stopRoots[0].payload.match(/Keep the output brief while the command runs\./g)?.length, 1,
    'duplicate identical steering prompts appear once in the root input');

  await f.invoke('PostToolUse');
  assert.equal(f.requests.length, afterStop + 1, 'later hook refreshes only the root, without replaying child spans');
  const replayedRoot = f.requests.at(-1);
  assert.ok(replayedRoot.payload.includes('"tool_call_count"'));
  assert.equal(replayedRoot.payload.match(/Keep the output brief while the command runs\./g)?.length, 1);
  assert.equal(f.requests.filter(({ payload }) => payload.includes('"tool_call_count"')).length, 2,
    'each root upload is a single span');
});
