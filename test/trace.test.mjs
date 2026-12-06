import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { buildSpans, parseTranscript } from '../traceroot.mjs';

const iso = (second) => `2026-12-06T18:00:${String(second).padStart(2, '0')}Z`;
const user = (step_index, content, extra = {}) => ({
  step_index,
  source: 'USER_EXPLICIT',
  type: 'USER_INPUT',
  status: 'DONE',
  created_at: iso(step_index),
  content,
  ...extra,
});
const model = (step_index, extra = {}) => ({
  step_index,
  source: 'MODEL',
  type: 'PLANNER_RESPONSE',
  status: 'DONE',
  created_at: iso(step_index),
  model: 'test-model',
  input_tokens: 10,
  cache_read_tokens: 2,
  output_tokens: 3,
  ...extra,
});
const toolResult = (step_index, content, extra = {}) => ({
  step_index,
  source: 'MODEL',
  type: 'GENERIC',
  status: 'DONE',
  created_at: iso(step_index),
  content,
  ...extra,
});
const transcript = (...rows) => rows.map((row) => JSON.stringify(row)).join('\n');
const attrs = (span) => span.attributes ?? {};
const baseEvent = {
  conversationId: 'conversation-test',
  hookEventName: 'Stop',
  terminationReason: 'finished',
  at: Date.parse(iso(20)),
  maxChars: 20000,
  captureImages: false,
};
const output = (span) => attrs(span)['traceroot.span.output'] ?? '';
const input = (span) => attrs(span)['traceroot.span.input'] ?? '';
const metadata = (span) => JSON.parse(attrs(span)['traceroot.span.metadata'] ?? '{}');
const imageData = (bytes) => `data:image/png;base64,${bytes.toString('base64')}`;
const imageMedia = (uri) => [{ mime_type: 'image/png', uri }];

test('missing token counts wait for Stop while genuine zero counts are usable live', () => {
  const missing = parseTranscript(transcript(
    user(1, 'tokenless prompt'),
    model(2, { input_tokens: undefined, output_tokens: undefined, cache_read_tokens: undefined, content: 'answer without counts' }),
  ));
  const liveMissing = buildSpans(missing, { ...baseEvent, hookEventName: 'PostToolUse' });
  assert.equal(liveMissing.length, 0);
  const stoppedMissing = buildSpans(missing, baseEvent);
  const stoppedLlm = stoppedMissing.find((span) => attrs(span)['traceroot.span.type'] === 'LLM');
  assert.ok(stoppedLlm);
  assert.equal(attrs(stoppedLlm)['llm.token_count.prompt'], undefined);
  assert.equal(attrs(stoppedLlm)['llm.token_count.completion'], undefined);

  const zero = parseTranscript(transcript(
    user(1, 'zero-count prompt'),
    model(2, { input_tokens: 0, cache_read_tokens: 0, output_tokens: 0, content: 'zero-count answer' }),
  ));
  const liveZero = buildSpans(zero, { ...baseEvent, hookEventName: 'PostToolUse' });
  const zeroLlm = liveZero.find((span) => attrs(span)['traceroot.span.type'] === 'LLM');
  assert.ok(zeroLlm);
  assert.equal(attrs(zeroLlm)['llm.token_count.prompt'], 0);
  assert.equal(attrs(zeroLlm)['llm.token_count.completion'], 0);
});

test('cancellation emits an incomplete tool without borrowing a later result', () => {
  const rows = parseTranscript(transcript(
    user(1, 'cancel while tool is running'),
    model(2, { tool_calls: [{ name: 'slow_tool', args: { request: 'cancel me' } }] }),
    // A later, unrelated row must not be mistaken for the missing step 3 result.
    toolResult(4, 'unrelated output'),
  ));
  const spans = buildSpans(rows, { ...baseEvent, terminationReason: 'CANCELED' });
  const tool = spans.find((span) => span.name === 'slow_tool');
  const root = spans.find((span) => span.name === 'Antigravity Turn');
  assert.ok(tool && root);
  assert.equal(attrs(tool)['traceroot.span.output'], undefined);
  assert.equal(metadata(tool).status, 'missing');
  assert.match(JSON.parse(attrs(root)['traceroot.span.metadata']).termination_reason, /CANCELED/);
  assert.doesNotMatch(JSON.stringify(attrs(tool)), /unrelated output/);
});

test('an error termination marks the root and preserves its error text', () => {
  const rows = parseTranscript(transcript(
    user(1, 'fail this turn'),
    model(2, { content: 'partial answer' }),
  ));
  const spans = buildSpans(rows, { ...baseEvent, terminationReason: 'ERROR', error: 'synthetic transport failure' });
  const root = spans.find((span) => span.name === 'Antigravity Turn');
  assert.ok(root);
  assert.equal(root.status, 'synthetic transport failure');
  assert.equal(metadata(root).error, 'synthetic transport failure');
  assert.equal(metadata(root).termination_reason, 'ERROR');
});

test('a Stop backfills an older missed turn as recovered', () => {
  const rows = parseTranscript(transcript(
    user(1, 'turn whose Stop was missed'),
    model(2, { content: 'earlier answer' }),
    user(3, 'current turn'),
    model(4, { content: 'current answer' }),
  ));
  const promptHash = createHash('sha256').update(JSON.stringify('current turn')).digest('hex').slice(0, 32);
  const spans = buildSpans(rows, { ...baseEvent, at: Date.parse(iso(5)), promptHash });
  const roots = spans.filter((span) => span.name === 'Antigravity Turn');
  assert.equal(roots.length, 2);
  const older = roots.find((span) => input(span).includes('missed'));
  const current = roots.find((span) => input(span).includes('current turn'));
  assert.equal(metadata(older).termination_reason, 'recovered');
  assert.equal(metadata(current).termination_reason, 'finished');
});

test('steering that overlaps a running tool joins the turn and duplicate text is shown once', () => {
  const rows = parseTranscript(transcript(
    user(1, 'same steering prompt'),
    model(2, { tool_calls: [{ name: 'long_tool', args: { work: true } }] }),
    toolResult(3, `Created At: ${iso(2)}\nCompleted At: ${iso(8)}\ncompleted`),
    user(4, 'same steering prompt', { created_at: iso(5) }),
    model(5, { content: 'resumed answer' }),
  ));
  const spans = buildSpans(rows, baseEvent);
  const roots = spans.filter((span) => span.name === 'Antigravity Turn');
  assert.equal(roots.length, 1);
  assert.equal((input(roots[0]).match(/same steering prompt/g) ?? []).length, 1);
});

test('uses the native wrappers as prompt boundaries and preserves embedded markup', () => {
  const rows = parseTranscript(transcript(
    user(1, '<USER_REQUEST>\nSummarize this <skill> literally.\n</USER_REQUEST>\n<ADDITIONAL_METADATA>The current local time is: 2026-12-06T18:00:01Z</ADDITIONAL_METADATA>'),
    model(2, { content: 'Done.' }),
  ));
  const spans = buildSpans(rows, baseEvent);
  const root = spans.find((span) => span.name === 'Antigravity Turn');
  assert.ok(root);
  assert.match(input(root), /Summarize this <skill> literally\./);
  assert.doesNotMatch(input(root), /ADDITIONAL_METADATA/);
});

test('malformed and unknown rows are ignored and the newest duplicate affects emitted spans once', () => {
  const rows = parseTranscript([
    JSON.stringify(model(2, { content: 'answer' })),
    '{broken json',
    JSON.stringify({ step_index: 3, source: 'MODEL', type: 'FUTURE_KIND', status: 'DONE', created_at: iso(3), content: 'unknown marker' }),
    JSON.stringify(user(1, '<USER_REQUEST>old prompt</USER_REQUEST>')),
    JSON.stringify(user(1, '<USER_REQUEST>new prompt</USER_REQUEST>')),
  ].join('\n'));
  const spans = buildSpans(rows, baseEvent);
  const root = spans.find((span) => span.name === 'Antigravity Turn');
  assert.ok(root);
  assert.match(input(root), /new prompt/);
  assert.doesNotMatch(input(root), /old prompt|unknown marker/);
});

test('a missing intermediate tool result is never assigned to the earlier call', () => {
  const rows = parseTranscript(transcript(
    user(1, '<USER_REQUEST>Do both</USER_REQUEST>'),
    model(2, { tool_calls: [
      { name: 'first_tool', args: { n: 1 } },
      { name: 'second_tool', args: { n: 2 } },
    ] }),
    // The first call has no result; the result at step 4 belongs to call two.
    toolResult(4, 'second result'),
    model(5, { content: 'Finished' }),
  ));
  const spans = buildSpans(rows, baseEvent);
  const first = spans.find((span) => span.name === 'first_tool');
  const second = spans.find((span) => span.name === 'second_tool');
  assert.ok(first && second);
  assert.doesNotMatch(attrs(first)['traceroot.span.output'] ?? '', /second result/);
  assert.match(attrs(second)['traceroot.span.output'], /second result/);
  assert.equal(metadata(first).status, 'missing');
  assert.equal(metadata(second).status, 'DONE');
});

test('emitted spans have bounded text, stable IDs, valid timing, and real counts', () => {
  const rows = parseTranscript(transcript(
    user(1, `<USER_REQUEST>${'x'.repeat(120)}\n${'tail'.repeat(30)}</USER_REQUEST>`),
    model(2, { content: 'ok' }),
  ));
  const event = { ...baseEvent, maxChars: 80 };
  const first = buildSpans(rows, event);
  const second = buildSpans(rows, event);
  assert.deepEqual(first.map(({ id, traceId, parentId }) => [id, traceId, parentId]), second.map(({ id, traceId, parentId }) => [id, traceId, parentId]));
  assert.equal(new Set(first.map((span) => span.id)).size, first.length);
  assert.ok(first.every((span) => Number.isFinite(span.start) && Number.isFinite(span.end) && span.end >= span.start));
  const llm = first.find((span) => attrs(span)['traceroot.span.type'] === 'LLM');
  assert.ok(llm);
  assert.equal(attrs(llm)['llm.token_count.prompt'], 12);
  assert.equal(attrs(llm)['llm.token_count.completion'], 3);
  assert.ok(input(llm).length <= event.maxChars);
  assert.match(input(llm), /middle elided/);
});

test('PostToolUse omits the root and Stop adds it with the same trace identity', () => {
  const rows = parseTranscript(transcript(
    user(1, '<USER_REQUEST>Run a command</USER_REQUEST>'),
    model(2, { tool_calls: [{ name: 'run_command', args: { command: 'true' } }] }),
    toolResult(3, 'ok'),
  ));
  const live = buildSpans(rows, { ...baseEvent, hookEventName: 'PostToolUse', at: Date.parse(iso(4)) });
  assert.equal(live.some((span) => span.name === 'Antigravity Turn'), false);
  const stopped = buildSpans(rows, { ...baseEvent, at: Date.parse(iso(5)) });
  const root = stopped.find((span) => span.name === 'Antigravity Turn');
  assert.ok(root);
  assert.equal(root.traceId, live[0].traceId);
});

test('Stop promptHash closes the matching prompt when two prompts share one second', () => {
  const sameSecond = iso(10);
  const firstPrompt = 'first same-second prompt';
  const promptHash = createHash('sha256').update(JSON.stringify(firstPrompt)).digest('hex').slice(0, 32);
  const rows = parseTranscript(transcript(
    user(1, firstPrompt, { created_at: sameSecond }),
    model(2, { content: 'First answer', created_at: sameSecond }),
    user(3, 'later prompt remains open', { created_at: sameSecond }),
  ));
  const spans = buildSpans(rows, { ...baseEvent, at: Date.parse(sameSecond), promptHash });
  const roots = spans.filter((span) => span.name === 'Antigravity Turn');
  assert.equal(roots.length, 1);
  assert.match(input(roots[0]), /first same-second prompt/);
  assert.doesNotMatch(input(roots[0]), /later prompt remains open/);
  assert.match(output(roots[0]), /First answer/);
});

test('reads native media paths only under the artifact directory and emits image bytes only when opted in', () => {
  const artifactDirectoryPath = mkdtempSync(join(tmpdir(), 'antigravity-artifacts-'));
  try {
    const localPath = join(artifactDirectoryPath, 'capture.png');
    const png = Buffer.from('89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489', 'hex');
    writeFileSync(localPath, png);
    const rows = parseTranscript(transcript(
      user(1, '<USER_REQUEST>What is this?</USER_REQUEST>', {
        media: [{ mime_type: 'image/png', uri: localPath }],
      }),
      model(2, { content: 'A test image.' }),
    ));
    const off = buildSpans(rows, { ...baseEvent, artifactDirectoryPath, captureImages: false });
    assert.doesNotMatch(JSON.stringify(off), /capture\.png|data:image/);
    const on = buildSpans(rows, { ...baseEvent, artifactDirectoryPath, captureImages: true });
    assert.match(JSON.stringify(on), /data:image\/png;base64,/);
    assert.doesNotMatch(JSON.stringify(on), /capture\.png/);
  } finally {
    rmSync(artifactDirectoryPath, { recursive: true, force: true });
  }
});

test('repeated images are sent once and every reference resolves to a truthful note', () => {
  const image = imageData(Buffer.from('test-png-bytes'));
  const rows = parseTranscript(transcript(
    user(1, 'inspect this image', { media: imageMedia(image) }),
    model(2, { tool_calls: [{ name: 'echo_image', args: {} }] }),
    toolResult(3, 'same image returned', { media: imageMedia(image) }),
    model(4, { content: 'Image inspected.' }),
  ));
  const spans = buildSpans(rows, { ...baseEvent, captureImages: true });
  const all = JSON.stringify(spans);
  assert.equal(all.split(image).length - 1, 1);
  assert.match(all, /\[image: see first model call\]/);
  assert.doesNotMatch(all, /\[image-ref:/);
});

test('an image larger than five MiB is omitted without leaking its payload', () => {
  const oversized = imageData(Buffer.alloc(5 * 1024 * 1024 + 1, 0x5a));
  const rows = parseTranscript(transcript(
    user(1, 'large image', { media: imageMedia(oversized) }),
    model(2, { content: 'Image received.' }),
  ));
  const spans = buildSpans(rows, { ...baseEvent, captureImages: true });
  const all = JSON.stringify(spans);
  assert.match(all, /\[image omitted: larger than 5 MiB\]/);
  assert.doesNotMatch(all, /data:image\/png;base64,/);
});

test('a span above eight MiB drops the largest images and updates references truthfully', () => {
  const firstImage = imageData(Buffer.alloc(4 * 1024 * 1024, 0x11));
  const secondImage = imageData(Buffer.alloc(4 * 1024 * 1024, 0x22));
  const rows = parseTranscript(transcript(
    user(1, 'two images', { media: imageMedia(firstImage).concat(imageMedia(secondImage)) }),
    model(2, { content: 'Both images received.' }),
  ));
  const spans = buildSpans(rows, { ...baseEvent, captureImages: true });
  const all = JSON.stringify(spans);
  assert.equal(all.split('data:image/png;base64,').length - 1, 1);
  assert.match(all, /\[image omitted: span larger than 8 MiB\]/);
  assert.match(all, /\[image: see first model call\]/);
  assert.doesNotMatch(all, /\[image-ref:/);
});

test('attributes an observed SYSTEM_MESSAGE report and child tools under the invoking tool in the parent trace', () => {
  const parentId = 'conversation-test';
  const childId = 'child-test';
  const rows = parseTranscript(transcript(
    user(1, '<USER_REQUEST>Delegate a task</USER_REQUEST>'),
    model(2, { tool_calls: [{ name: 'invoke_subagent', args: { task: 'inspect' } }] }),
    toolResult(3, `Created the following subagent\n{"conversationId":"${childId}","logAbsoluteUri":"file:///tmp/private-child-log"}`),
    model(4, { content: 'Parent answer' }),
  ));
  const childRows = parseTranscript(transcript(
    {
      step_index: 1,
      source: 'SYSTEM',
      type: 'SYSTEM_MESSAGE',
      status: 'DONE',
      created_at: iso(5),
      content: `<SYSTEM_MESSAGE>\n[Message] timestamp=${iso(5)} sender=${parentId} priority=NORMAL content=Child report\n</SYSTEM_MESSAGE>`,
    },
    model(2, { tool_calls: [{ name: 'child_tool', args: { query: 'safe' } }] }),
    toolResult(3, 'child tool output'),
    model(4, { content: 'Child answer' }),
  ));
  const spans = buildSpans(rows, {
    ...baseEvent,
    readChild: (link) => link.conversationId === childId ? { rows: childRows } : undefined,
  });
  const call = spans.find((span) => span.name === 'invoke_subagent');
  const childAgent = spans.find((span) => span.name === 'Antigravity Turn' && span.parentId === call?.id);
  const childLlm = spans.find((span) => span.name === 'test-model' && span.parentId === childAgent?.id);
  const childTool = spans.find((span) => span.name === 'child_tool');
  assert.ok(call && childAgent && childLlm && childTool);
  assert.equal(childAgent.traceId, spans.find((span) => span.name === 'Antigravity Turn').traceId);
  assert.equal(childTool.traceId, childAgent.traceId);
  assert.equal(childTool.parentId, childLlm.id);
  assert.ok(spans.every((span) => span.traceId === childAgent.traceId));
  assert.equal(metadata(childAgent).conversation_id, parentId);
  assert.match(input(childAgent), /Child report/);
  assert.ok(attrs(childTool)['traceroot.span.path'].includes('invoke_subagent'));
});

test('a helper report after a new prompt resumes its original turn and leaves the new turn open', () => {
  const childId = 'reporting-helper';
  const rows = parseTranscript(transcript(
    user(1, 'first turn asks for help'),
    model(2, { model: 'parent-model', tool_calls: [{ name: 'invoke_subagent', args: { task: 'research' } }] }),
    toolResult(3, `Created the following subagent\n{"conversationId":"${childId}","logAbsoluteUri":"file:///tmp/child-log"}`),
    user(4, 'second turn stays open'),
    model(5, { model: 'second-model', tool_calls: [{ name: 'second_turn_tool', args: { query: 'open' } }] }),
    toolResult(6, 'second turn tool result'),
    {
      step_index: 7,
      source: 'SYSTEM',
      type: 'SYSTEM_MESSAGE',
      status: 'DONE',
      created_at: iso(7),
      content: `<SYSTEM_MESSAGE>\n[Message] timestamp=${iso(7)} sender=${childId} priority=NORMAL content=Helper report for first turn\n</SYSTEM_MESSAGE>`,
    },
    model(8, { model: 'resumed-parent-model', content: 'First turn resumes after helper report' }),
  ));
  const spans = buildSpans(rows, {
    ...baseEvent,
    hookEventName: 'PostToolUse',
    at: Date.parse(iso(10)),
  });
  const firstTurn = spans.find((span) => span.name === 'parent-model' && attrs(span)['traceroot.llm.model'] === 'parent-model');
  const resumed = spans.find((span) => span.name === 'resumed-parent-model');
  const secondTurnTool = spans.find((span) => span.name === 'second_turn_tool');
  assert.ok(firstTurn && resumed && secondTurnTool);
  assert.equal(resumed.traceId, firstTurn.traceId);
  assert.notEqual(resumed.traceId, secondTurnTool.traceId);
  assert.match(input(resumed), /Helper report for first turn/);
  assert.equal(spans.some((span) => span.name === 'Antigravity Turn'), false);
});

test('nested subagents stay in one trace and a child cycle is cut off', () => {
  const parentId = 'conversation-test';
  const childOneId = 'nested-one';
  const childTwoId = 'nested-two';
  const link = (conversationId) => `Created the following subagent\n{"conversationId":"${conversationId}","logAbsoluteUri":"file:///tmp/${conversationId}"}`;
  const reportRow = (step_index, sender) => ({
    step_index,
    source: 'SYSTEM',
    type: 'SYSTEM_MESSAGE',
    status: 'DONE',
    created_at: iso(step_index),
    content: `<SYSTEM_MESSAGE>\n[Message] timestamp=${iso(step_index)} sender=${sender} priority=NORMAL content=work assignment\n</SYSTEM_MESSAGE>`,
  });
  const parentRows = parseTranscript(transcript(
    user(1, 'start nested work'),
    model(2, { model: 'parent-model', tool_calls: [{ name: 'invoke_subagent', args: { task: 'one' } }] }),
    toolResult(3, link(childOneId)),
    model(4, { model: 'parent-model', content: 'Parent done.' }),
  ));
  const childOneRows = parseTranscript(transcript(
    reportRow(1, parentId),
    model(2, { model: 'agent-one-model', tool_calls: [{ name: 'invoke_subagent', args: { task: 'two' } }] }),
    toolResult(3, link(childTwoId)),
    model(4, { model: 'agent-one-model', content: 'Child one done.' }),
  ));
  const childTwoRows = parseTranscript(transcript(
    reportRow(1, childOneId),
    model(2, { model: 'agent-two-model', tool_calls: [{ name: 'invoke_subagent', args: { task: 'cycle to parent' } }] }),
    toolResult(3, link(parentId)),
    model(4, { model: 'agent-two-model', content: 'Child two done.' }),
  ));
  const children = new Map([[childOneId, childOneRows], [childTwoId, childTwoRows], [parentId, parentRows]]);
  const spans = buildSpans(parentRows, {
    ...baseEvent,
    readChild: (child) => children.has(child.conversationId) ? { rows: children.get(child.conversationId) } : undefined,
  });
  const agentRoots = spans.filter((span) => span.name === 'Antigravity Turn');
  assert.equal(agentRoots.length, 3);
  const parentCall = spans.find((span) => span.name === 'invoke_subagent' && attrs(span)['traceroot.span.path'].includes('parent-model'));
  const childOneRoot = agentRoots.find((span) => span.parentId === parentCall?.id);
  const childOneCall = spans.find((span) => span.name === 'invoke_subagent' && attrs(span)['traceroot.span.path'].includes('agent-one-model'));
  const childTwoRoot = agentRoots.find((span) => span.parentId === childOneCall?.id);
  const cycleCall = spans.find((span) => span.name === 'invoke_subagent' && attrs(span)['traceroot.span.path'].includes('agent-two-model'));
  assert.ok(parentCall && childOneRoot && childOneCall && childTwoRoot && cycleCall);
  assert.equal(agentRoots.some((span) => span.parentId === cycleCall.id), false);
  assert.equal(new Set(spans.map((span) => span.id)).size, spans.length);
  assert.ok(spans.every((span) => span.traceId === agentRoots[0].traceId));
});

test('late child output joins the already stopped parent trace on a later hook', () => {
  const parentId = 'conversation-test';
  const childId = 'late-child';
  const rows = parseTranscript(transcript(
    user(1, 'start a background helper'),
    model(2, { model: 'parent-model', tool_calls: [{ name: 'invoke_subagent', args: { task: 'finish later' } }] }),
    toolResult(3, `Created the following subagent\n{"conversationId":"${childId}","logAbsoluteUri":"file:///tmp/${childId}"}`),
    model(4, { model: 'parent-model', content: 'Parent stopped first.' }),
  ));
  const stopped = buildSpans(rows, { ...baseEvent, at: Date.parse(iso(5)), readChild: () => undefined });
  const stoppedRoot = stopped.find((span) => span.name === 'Antigravity Turn');
  const call = stopped.find((span) => span.name === 'invoke_subagent');
  assert.ok(stoppedRoot && call);
  assert.equal(stopped.some((span) => span.name === 'late-child-model'), false);

  const childRows = parseTranscript(transcript(
    {
      step_index: 1,
      source: 'SYSTEM',
      type: 'SYSTEM_MESSAGE',
      status: 'DONE',
      created_at: iso(6),
      content: `<SYSTEM_MESSAGE>\n[Message] timestamp=${iso(6)} sender=${parentId} priority=NORMAL content=Late helper task\n</SYSTEM_MESSAGE>`,
    },
    model(2, { model: 'late-child-model', content: 'Late helper answer.' }),
  ));
  const later = buildSpans(rows, {
    ...baseEvent,
    hookEventName: 'PostToolUse',
    at: Date.parse(iso(7)),
    readChild: (link) => link.conversationId === childId ? { rows: childRows } : undefined,
  });
  const childRoot = later.find((span) => span.name === 'Antigravity Turn' && span.parentId === call.id);
  assert.ok(childRoot);
  assert.equal(childRoot.traceId, stoppedRoot.traceId);
  assert.equal(later.some((span) => span.name === 'Antigravity Turn' && !span.parentId), false);
  assert.match(output(childRoot), /Late helper answer/);
});

test('arbitrary malformed JSONL never makes parsing or span construction throw', () => {
  // Seeded LCG makes this malformed-input regression stable and reproducible.
  let seed = 0x51a7;
  const random = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32);
  const junk = Array.from({ length: 80 }, () => {
    const size = Math.floor(random() * 80);
    return Array.from({ length: size }, () => String.fromCharCode(32 + Math.floor(random() * 90))).join('');
  });
  const source = [JSON.stringify(user(10, '<USER_REQUEST>valid</USER_REQUEST>')), ...junk, JSON.stringify(model(11, { content: 'ok' }))].join('\n');
  assert.doesNotThrow(() => {
    const rows = parseTranscript(source);
    buildSpans(rows, baseEvent);
  });
});
