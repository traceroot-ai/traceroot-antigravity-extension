import { spawn, spawnSync } from 'node:child_process';
import { createHash, randomUUID } from 'node:crypto';
import {
  appendFileSync, existsSync, mkdirSync, openSync, closeSync, constants, fstatSync, readFileSync, readSync,
  readdirSync, realpathSync, renameSync, rmdirSync, rmSync, statSync, utimesSync, writeFileSync,
} from 'node:fs';
import { homedir } from 'node:os';
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import { gzipSync } from 'node:zlib';

const NAME = 'traceroot-antigravity-extension';
const VERSION = '0.1.0';
const TITLE = 'Antigravity Turn';
const MiB = 1024 * 1024;
const PREFIX = 'traceroot.span.';
const IMAGE = /data:image\/(?:png|jpeg|gif|webp);base64,[A-Za-z0-9+/]+={0,2}/g;
const IMAGE_OMITTED = '[image omitted: larger than 5 MiB]';
const IMAGE_SPAN_OMITTED = '[image omitted: span larger than 8 MiB]';
const text = (value) => typeof value === 'string' ? value : '';
const array = (value) => Array.isArray(value) ? value : [];
const object = (value) => value !== null && typeof value === 'object' && !Array.isArray(value);
const json = (value) => { try { return JSON.parse(value); } catch { return undefined; } };
const millis = (value) => Date.parse(text(value));
const hash = (value, length) => createHash('sha256').update(JSON.stringify(value)).digest('hex').slice(0, length);
const identity = (row) => `${row.step_index}@${row.created_at}`;
const count = (value) => Number.isSafeInteger(value) && value >= 0 ? value : undefined;
const normalStop = (reason) => !reason || ['NO_TOOL_CALL', 'model_stop', 'finished'].includes(reason);
const stopped = (event) => event.hookEventName === 'Stop';
const isModel = (row) => row.type === 'PLANNER_RESPONSE' && row.source === 'MODEL';
const isPrompt = (row) => row.type === 'USER_INPUT' && row.source === 'USER_EXPLICIT';
const isResult = (row) => row?.type === 'GENERIC' && row.source === 'MODEL';
const TYPES = new Set(['USER_INPUT', 'PLANNER_RESPONSE', 'GENERIC', 'SYSTEM_MESSAGE', 'ERROR_MESSAGE']);
const isDone = (row) => ['DONE', 'ERROR', 'FAILED', 'CANCELED', 'CANCELLED'].includes(row?.status);

export function parseTranscript(contents) {
  const rows = new Map();
  for (const line of text(contents).split('\n')) {
    const row = json(line);
    if (object(row) && count(row.step_index) !== undefined && TYPES.has(row.type) &&
        Number.isFinite(millis(row.created_at))) {
      rows.set(row.step_index, row);
    }
  }
  return [...rows.values()].sort((first, second) => first.step_index - second.step_index);
}

function readOptional(path) {
  try { return readFileSync(path, 'utf8'); }
  catch (error) { if (error.code !== 'ENOENT') throw error; }
}

function readSettings(path) {
  try {
    const value = json(readOptional(path));
    return object(value) ? value : {};
  } catch {
    return {};
  }
}

export function settings(cwd, env = process.env, home = homedir()) {
  const user = readSettings(join(home, '.gemini', 'config', 'traceroot.json'));
  const project = cwd ? readSettings(join(cwd, '.agents', 'traceroot.json')) : {};
  const value = (key, suffix, variable = `TRACEROOT_ANTIGRAVITY_${suffix}`, fallback, local = true) =>
    text(env[variable]).trim() || text(env[fallback]).trim() ||
    (local ? project[key] ?? user[key] : user[key]);
  const on = (x) => x === true || x === 1 || ['true', '1'].includes(text(x).toLowerCase());
  const size = (x, fallback) => {
    const n = typeof x === 'number' || typeof x === 'string' ? Number(x) : NaN;
    return Number.isSafeInteger(n) && n > 0 ? n : fallback;
  };
  return {
    enabled: on(value('enabled', '', 'TRACE_TO_TRACEROOT')),
    apiKey: text(value('api_key', 'API_KEY', undefined, 'TRACEROOT_API_KEY', false)).trim(),
    host: text(value('host_url', 'HOST_URL', undefined, 'TRACEROOT_HOST_URL', false)).trim() || 'https://app.traceroot.ai',
    environment: text(value('environment', '', 'TRACEROOT_ENVIRONMENT')),
    userId: text(value('user_id', 'USER_ID')),
    maxChars: size(value('max_chars', 'MAX_CHARS'), 20000),
    maxBytes: size(value('max_request_bytes', 'MAX_REQUEST_BYTES'), 12 * MiB),
    captureImages: on(value('capture_images', 'CAPTURE_IMAGES', undefined, undefined, false)),
    debug: on(value('debug', 'DEBUG')),
    failOnError: on(value('fail_on_error', 'FAIL_ON_ERROR')),
    logPath: join(home, '.gemini', 'state', 'traceroot', 'debug.log'),
  };
}

function debug(config, message) {
  if (!config.debug) return;
  try {
    mkdirSync(dirname(config.logPath), { recursive: true, mode: 0o700 });
    const safe = config.apiKey ? message.replaceAll(config.apiKey, '[redacted]') : message;
    appendFileSync(config.logPath, `${new Date().toISOString()} ${safe.replace(/[\r\n]/g, ' ')}\n`, { mode: 0o600 });
  } catch {}
}

function truncate(value, limit) {
  if (value.length <= limit) return value;
  const marker = `…[${value.length} chars, middle elided]…`;
  if (marker.length >= limit) return marker.slice(0, limit);
  const kept = limit - marker.length;
  const head = Math.ceil(kept / 2);
  return value.slice(0, head) + marker + value.slice(value.length - (kept - head));
}

function gitInfo(cwd) {
  if (!cwd) return {};
  const git = (...args) => {
    const result = spawnSync('git', args, { cwd, encoding: 'utf8', timeout: 1000, windowsHide: true });
    return result.status === 0 ? result.stdout.trim() : '';
  };
  const origin = git('config', '--get', 'remote.origin.url');
  const repo = origin.match(/^(?:git@github\.com:|(?:https|ssh|git):\/\/(?:git@)?github\.com\/)\b([\w.-]+\/[\w.-]+)\/?$/i)?.[1];
  const ref = git('rev-parse', 'HEAD');
  return {
    'traceroot.git.repo': repo?.replace(/\.git$/, ''),
    'traceroot.git.ref': /^[a-f0-9]{40}$/.test(ref) ? ref : undefined,
  };
}

function userText(row) {
  const value = text(row.content);
  const wrapper = value.match(/^<USER_REQUEST>\r?\n?([\s\S]*)<\/USER_REQUEST>(?=\s*(?:<ADDITIONAL_METADATA>|$))/);
  return wrapper ? wrapper[1].replace(/\r?\n$/, '') : value;
}

function report(row) {
  if (row.type !== 'SYSTEM_MESSAGE' || row.source !== 'SYSTEM') return;
  const match = text(row.content).match(/(?:^|\n)<SYSTEM_MESSAGE>\s*\n\[Message\] timestamp=(\S+) sender=([\w-]+) priority=\S+ content=([\s\S]*?)\n<\/SYSTEM_MESSAGE>/);
  if (match) return { time: millis(match[1]), sender: match[2], content: match[3] };
}

function invocationLinks(output) {
  if (!output.startsWith('Created the following subagent')) return [];
  return [...output.matchAll(/\{[^{}]*"conversationId"[^{}]*\}/g)]
    .map((match) => json(match[0]))
    .filter((link) => object(link) && /^[\w-]+$/.test(text(link.conversationId)) && text(link.logAbsoluteUri));
}

function toolResult(row, model) {
  const value = text(row?.content);
  const header = /^Created At: ([^\r\n]+)\r?\nCompleted At: ([^\r\n]+)(?:\r?\n|$)/;
  let output = value;
  let start;
  let end;
  let times;
  while ((times = output.match(header))) {
    if (!Number.isFinite(start)) start = millis(times[1]);
    end = millis(times[2]);
    output = output.slice(times[0].length);
  }
  start = Number.isFinite(start) ? start : millis((row ?? model).created_at);
  end = Number.isFinite(end) ? Math.max(start, end) : start;
  const exit = output.match(/^Command exited with code (-?\d+)\./)?.[1];
  const exitCode = count(row?.exit_code) ?? (exit === undefined ? undefined : Number(exit));
  const failed = (exitCode !== undefined && exitCode !== 0) || Boolean(row?.error) ||
    ['ERROR', 'FAILED'].includes(row?.status);
  return { output, start, end, exitCode, failed, error: text(row?.error) || (failed ? output : '') };
}

function callsFor(row, byStep) {
  return array(row.tool_calls).flatMap((call, index) => {
    if (!object(call) || !text(call.name)) return [];
    const step = row.step_index + index + 1;
    const candidate = byStep.get(step);
    const result = isResult(candidate) ? candidate : undefined;
    let args = call.args;
    for (let layers = 0; typeof args === 'string' && layers < 2; layers += 1) {
      const decoded = json(args);
      if (decoded === undefined) break;
      args = decoded;
    }
    return [{ name: call.name, args, step, result }];
  });
}

function collectTurns(rows, event, state, child) {
  const byStep = new Map(rows.map((row) => [row.step_index, row]));
  const turns = [];
  const owners = new Map();
  const toolOwners = new Map();
  let active;
  let turn;
  let pendingReport;
  const add = (row, prompt) => {
    const id = identity(row);
    const next = { id, prompts: [{ row, prompt }], models: [], start: millis(row.created_at), end: millis(row.created_at) };
    turns.push(next);
    return next;
  };
  for (const row of rows) {
    const time = millis(row.created_at);
    const message = report(row);
    if (child && message?.sender === child.parent) {
      active = turn = add(row, message.content);
    } else if (isPrompt(row)) {
      const last = active?.models.at(-1);
      const knownStop = state.stops?.[event.conversationId]?.[active?.id];
      // A saved Stop closes the turn after its last prompt, including any
      // steering already attributed to it before the Stop was recorded.
      const afterStop = knownStop && (Number.isSafeInteger(knownStop.lastPromptIndex)
        ? row.step_index > knownStop.lastPromptIndex
        : Number.isFinite(knownStop.at) && time > knownStop.at);
      const overlaps = last?.calls.some(({ result }) => result && toolResult(result, last.row).end > time);
      if (active && !afterStop && overlaps) {
        active.prompts.push({ row, prompt: userText(row) });
      } else {
        active = add(row, userText(row));
      }
      turn = active;
      pendingReport = undefined;
    } else if (message && active) {
      turn = owners.get(message.sender) ?? active;
      pendingReport = message;
      turn.end = Math.max(turn.end, time);
    } else if (isModel(row) && turn) {
      const calls = callsFor(row, byStep);
      turn.models.push({ row, calls, report: pendingReport });
      pendingReport = undefined;
      for (const call of calls) {
        if (call.result) toolOwners.set(call.step, turn);
        if (call.name === 'invoke_subagent' && call.result) {
          for (const link of invocationLinks(toolResult(call.result, row).output)) {
            owners.set(link.conversationId, turn);
          }
        }
      }
      turn.end = Math.max(turn.end, time);
      if (!calls.length && isDone(row) && text(row.content)) turn = active;
    } else if (isResult(row)) {
      const owner = toolOwners.get(row.step_index);
      if (owner) owner.end = Math.max(owner.end, time, toolResult(row, row).end);
    } else if (turn && row.type === 'ERROR_MESSAGE') {
      turn.error = text(row.error);
      turn.end = Math.max(turn.end, time);
    }
  }
  const latestStop = stopped(event) ? stopTurn(turns, event) : undefined;
  const knownStops = state.stops?.[event.conversationId];
  const childStops = new Map(array(knownStops?.events).map((stop) => [stopTurn(turns, stop)?.id, stop]));
  for (const item of turns) {
    const known = knownStops?.[item.id] ?? childStops.get(item.id);
    const edge = item === latestStop ? event : undefined;
    const recovered = latestStop && item.start <= latestStop.start && item !== latestStop &&
      item.prompts[0].row.step_index < latestStop.prompts[0].row.step_index;
    item.reason = edge?.terminationReason || known?.reason || (edge ? 'finished' : recovered ? 'recovered' : '');
    item.failed = Boolean(item.reason && (/ERROR|MAX_|FAILED/i.test(item.reason) || edge?.error || known?.hadError));
    item.finishError = edge?.error || state.stopErrors?.get(event.conversationId)?.get(item.id) ||
      (item.failed && item.error) || '';
    const last = item.models.at(-1);
    const stopAt = known?.at ?? (edge?.promptHash && edge.at);
    // The planner's created_at is its start. In a live normal Stop, the
    // hook start gives the observable end of the final tool-free response.
    if (normalStop(item.reason) && last && !last.calls.length && text(last.row.content) &&
        Number.isFinite(stopAt) && stopAt >= item.end) {
      last.completedAt = stopAt;
      item.end = stopAt;
    }
  }
  return turns;
}

function stopTurn(turns, event) {
  const eligible = (item) => item.start <= (event.at ?? Infinity);
  return (event.promptHash && turns.findLast((item) => eligible(item) &&
    item.prompts.some(({ prompt }) => hash(prompt, 32) === event.promptHash))) ||
    turns.findLast(eligible);
}

function imagePath(uri, base) {
  if (uri.startsWith('file:')) {
    try { uri = fileURLToPath(uri); } catch { return; }
  }
  if (!base || !isAbsolute(uri)) return;
  try {
    const path = realpathSync(uri);
    const rest = relative(realpathSync(base), path);
    if (!rest || rest === '..' || rest.startsWith(`..${sep}`) || isAbsolute(rest)) return;
    return path;
  } catch {}
}

function mediaImages(row, base) {
  return array(row?.media).flatMap((item) => {
    const mime = text(item?.mime_type);
    const uri = text(item?.uri);
    if (!/^image\/(?:png|jpeg|gif|webp)$/.test(mime)) return [];
    if (uri.startsWith('data:')) return uri.match(IMAGE) ?? [];
    const path = imagePath(uri, base);
    if (!path) return [];
    try {
      const file = openSync(path, constants.O_RDONLY | constants.O_NONBLOCK | (constants.O_NOFOLLOW ?? 0));
      try {
        const info = fstatSync(file);
        if (!info.isFile()) return [];
        if (info.size > 5 * MiB) return [IMAGE_OMITTED];
        const bytes = Buffer.alloc(Math.min(info.size + 1, 5 * MiB + 1));
        let offset = 0;
        while (offset < bytes.length) {
          const length = readSync(file, bytes, offset, bytes.length - offset, offset);
          if (!length) break;
          offset += length;
        }
        if (offset > 5 * MiB) return [IMAGE_OMITTED];
        if (!offset) return [];
        return [`data:${mime};base64,${bytes.subarray(0, offset).toString('base64')}`];
      } finally { closeSync(file); }
    } catch { return []; }
  });
}

function contentPolicy(event) {
  const max = event.maxChars ?? 20000;
  const prior = new Map();
  const referenced = new Map();
  const scrub = (value) => {
    const safe = event.apiKey ? value.replaceAll(event.apiKey, '[redacted]') : value;
    return truncate(safe.replace(IMAGE, event.captureImages ? '[image]' : ''), max);
  };
  const display = (value, media, note) => {
    if (!event.captureImages) return scrub(value);
    const images = [...value.matchAll(IMAGE)].map(([image]) => image).concat(media);
    const body = scrub(value.replace(IMAGE, '').trim());
    const parts = body ? [body] : [];
    for (const image of new Set(images)) {
      if (image === IMAGE_OMITTED || Buffer.byteLength(image.slice(image.indexOf(',') + 1), 'base64') > 5 * MiB) {
        parts.push(IMAGE_OMITTED);
      } else {
        const key = hash(image, 32);
        const previous = prior.get(key);
        if (!previous) {
          prior.set(key, { image, note });
          parts.push(image);
        } else {
          const token = `[image-ref:${key}]`;
          referenced.set(token, previous);
          parts.push(token);
        }
      }
    }
    return parts.join('\n');
  };
  const reference = (value, note) => value.replace(IMAGE, (image) => {
    const key = hash(image, 32);
    const token = `[image-ref:${key}]`;
    referenced.set(token, prior.get(key) ?? { image, note });
    return token;
  });
  const fit = (spans) => {
    const omitted = new Set();
    for (const span of spans) {
      const images = Object.values(span.attributes).flatMap((value) => typeof value === 'string' ? value.match(IMAGE) ?? [] : []);
      let bytes = Buffer.byteLength(JSON.stringify(span.attributes));
      for (const image of images.sort((a, b) => b.length - a.length)) {
        if (bytes <= 8 * MiB) break;
        omitted.add(image);
        bytes -= image.length - IMAGE_SPAN_OMITTED.length;
        for (const [key, value] of Object.entries(span.attributes)) {
          if (typeof value === 'string') span.attributes[key] = value.replace(image, IMAGE_SPAN_OMITTED);
        }
      }
    }
    for (const span of spans) {
      for (const [key, value] of Object.entries(span.attributes)) {
        if (typeof value !== 'string') continue;
        span.attributes[key] = value.replace(/\[image-ref:[a-f0-9]{32}\]/g, (token) => {
          const target = referenced.get(token);
          return target && (omitted.has(target.image) ? IMAGE_SPAN_OMITTED : target.note) || token;
        });
      }
    }
  };
  return { scrub, display, reference, fit };
}

function describeSpan(context, id, parentId, name, type, path, start, end) {
  return {
    id, parentId, traceId: context.traceId, name, start, end: Math.max(start, end),
    attributes: {
      [PREFIX + 'type']: type,
      [PREFIX + 'path']: path,
      'traceroot.trace.session_id': context.rootConversationId,
      'traceroot.sdk.name': NAME,
      'traceroot.sdk.version': VERSION,
      'traceroot.trace.user_id': context.userId || undefined,
      'traceroot.environment': context.environment || undefined,
    },
  };
}

function storeIO(span, name, value) {
  if (value) span.attributes[PREFIX + name] = value;
}

function metadata(span, value) {
  span.attributes[PREFIX + 'metadata'] = JSON.stringify(value);
}

function promptInputs(prompts, context, policy, modelIndex, seen) {
  const note = modelIndex === 0 ? '[image: see first model call]' : `[image: see model call ${modelIndex}]`;
  const input = [];
  const root = [];
  for (const { row, prompt } of prompts) {
    const media = context.captureImages ? mediaImages(row, context.artifactDirectoryPath) : [];
    const key = JSON.stringify([prompt, media]);
    if (seen.has(key)) continue;
    seen.add(key);
    const rendered = policy.display(prompt, media, note);
    if (rendered) {
      input.push(rendered);
      root.push(policy.reference(rendered, note));
    }
  }
  return { input: input.join('\n\n'), root: root.join('\n\n') };
}

function buildTurn(turn, context, state, ancestry, rootParent, rootPath) {
  const policy = contentPolicy(context);
  const seed = [context.conversationId, turn.id];
  const rootId = hash([NAME, 'turn', seed], 16);
  const children = [];
  const prompts = [];
  const shown = new Set();
  let promptIndex = 0;
  let previousEnd = turn.start;
  let previousTools = [];
  let final = '';
  let model;
  let modelProvider = text(context.modelProvider);
  let version = text(context.antigravityVersion);
  let toolCount = 0;
  for (const [index, { row, calls, report: message, completedAt }] of turn.models.entries()) {
    const modelTime = millis(row.created_at);
    const fresh = [];
    while (promptIndex < turn.prompts.length && turn.prompts[promptIndex].row.step_index < row.step_index) {
      fresh.push(turn.prompts[promptIndex++]);
    }
    const input = promptInputs(fresh, context, policy, index, shown);
    if (input.root) prompts.push(input.root);
    const modelId = hash([NAME, 'model', seed, row.step_index], 16);
    model = text(row.model) || model || text(context.modelName);
    modelProvider = text(row.model_provider) || modelProvider;
    version = text(row.antigravity_version) || version;
    const modelName = text(row.model) || 'model';
    const modelPath = [...rootPath, modelName];
    const from = index === 0 ? turn.start : Math.min(modelTime, Math.max(turn.start, message?.time || previousEnd));
    const llm = describeSpan(context, modelId, rootId, modelName, 'LLM', modelPath, from, completedAt ?? modelTime);
    if (row.model) llm.attributes['traceroot.llm.model'] = text(row.model);
    const promptCount = count(row.input_tokens);
    const cachedCount = count(row.cache_read_tokens);
    const outputCount = count(row.output_tokens);
    const thinkingCount = count(row.thinking_tokens);
    if (promptCount !== undefined) llm.attributes['llm.token_count.prompt'] = promptCount + (cachedCount ?? 0);
    if (cachedCount !== undefined) llm.attributes['llm.token_count.prompt_details.cache_read'] = cachedCount;
    if (outputCount !== undefined) llm.attributes['llm.token_count.completion'] = outputCount;
    if (thinkingCount !== undefined) llm.attributes['llm.token_count.completion_details.reasoning'] = thinkingCount;
    metadata(llm, { step_index: index });
    const feeds = previousTools.length ? JSON.stringify(previousTools) : '';
    storeIO(llm, 'input', [input.input, message && policy.scrub(message.content), feeds].filter(Boolean).join('\n\n'));
    const result = {};
    if (text(row.content).trim()) {
      final = row.content;
      result.content = policy.scrub(final);
    }
    const reasoning = typeof row.thinking === 'string' ? row.thinking : array(row.thinking).map((part) => text(part?.text ?? part)).join('');
    if (reasoning) result.reasoning = policy.scrub(reasoning);
    if (calls.length) result.tool_calls = calls.map(({ name, args }) => ({
      name, input: ioValue(args, policy),
    }));
    if (Object.keys(result).length) storeIO(llm, 'output', JSON.stringify(result));
    if (turn.reason || (isDone(row) && promptCount !== undefined && outputCount !== undefined && calls.every((call) => isDone(call.result)))) {
      children.push(llm);
    }
    previousTools = [];
    previousEnd = modelTime;
    for (const call of calls) {
      toolCount += 1;
      const result = toolResult(call.result, row);
      const callId = `${turn.id}:${call.step}`;
      const toolId = hash([NAME, 'tool', seed, call.step], 16);
      const path = [...modelPath, call.name];
      const span = describeSpan(context, toolId, modelId, call.name, 'TOOL', path, result.start, result.end);
      const output = policy.display(result.output, context.captureImages ? mediaImages(call.result, context.artifactDirectoryPath) : [],
        `[image: see tool call ${callId}]`);
      storeIO(span, 'input', typeof call.args === 'string' ? policy.scrub(call.args) : JSON.stringify(ioValue(call.args, policy)));
      storeIO(span, 'output', output);
      metadata(span, { call_id: callId, status: text(call.result?.status) || 'missing', exit_code: result.exitCode,
        error: result.error ? policy.scrub(result.error) : undefined });
      if (result.failed) span.status = policy.scrub(result.error).slice(0, 200) || 'Tool failed';
      if (turn.reason || isDone(call.result)) children.push(span);
      if (call.result) {
        previousTools.push({ name: call.name, output: policy.reference(output, `[image: see tool call ${callId}]`) });
      }
      previousEnd = Math.max(previousEnd, result.end);
      llm.end = Math.max(llm.end, result.end);

      if (call.name === 'invoke_subagent' && isDone(call.result)) {
        for (const link of invocationLinks(result.output)) {
          const childRows = context.readChild?.(link);
          if (!childRows || ancestry.has(link.conversationId) || ancestry.size >= 32) continue;
          ancestry.add(link.conversationId);
          const childContext = {
            ...context, conversationId: link.conversationId, hookEventName: '',
            artifactDirectoryPath: childRows.artifactDirectoryPath,
          };
          const rounds = collectTurns(childRows.rows, childContext, state, { parent: context.conversationId });
          for (const [roundIndex, round] of rounds.entries()) {
            if (!round.reason && roundIndex < rounds.length - 1) round.reason = 'finished';
            const last = round.models.at(-1);
            if (!round.reason && last && isDone(last.row) && !last.calls.length && text(last.row.content)) round.reason = 'finished';
            children.push(...buildTurn(round, childContext, state, ancestry, toolId, [...path, TITLE]));
          }
        }
      }
    }
  }
  const remaining = turn.prompts.slice(promptIndex);
  if (remaining.length) {
    const display = promptInputs(remaining, { ...context, captureImages: false }, policy, 0, shown);
    if (display.root) prompts.push(display.root);
  }
  const root = describeSpan(context, rootId, rootParent, TITLE, 'AGENT', rootPath, turn.start, turn.end);
  storeIO(root, 'input', prompts.join('\n\n'));
  storeIO(root, 'output', policy.scrub(final));
  metadata(root, {
    conversation_id: context.rootConversationId, turn_id: turn.id, model: model || undefined,
    tool_call_count: toolCount, termination_reason: turn.reason, tag: 'antigravity',
    antigravity_version: version || undefined,
    model_provider: modelProvider || undefined,
    error: turn.finishError ? policy.scrub(turn.finishError) : undefined,
  });
  if (!rootParent) Object.assign(root.attributes, context.git);
  if (turn.failed) root.status = policy.scrub(turn.finishError || turn.reason).slice(0, 200);
  const spans = turn.reason ? [...children, root] : children;
  policy.fit(spans);
  return spans;
}

function ioValue(value, policy) {
  if (typeof value === 'string') return policy.scrub(value);
  if (value === undefined) return;
  const encoded = JSON.stringify(value);
  const limited = policy.scrub(encoded);
  return json(limited) ?? limited;
}

export function buildSpans(rows, event, state = {}) {
  if (!text(event.conversationId)) return [];
  const ancestry = new Set([event.conversationId]);
  const turns = collectTurns(rows, event, state);
  return turns.flatMap((turn) => buildTurn(turn, {
    ...event,
    rootConversationId: event.conversationId,
    traceId: hash([NAME, 'trace', event.conversationId, turn.id], 32),
  }, state, ancestry, undefined, [TITLE]));
}

// OTLP protobuf field numbers follow opentelemetry/proto/{common,trace,collector/trace}/v1.
const EMPTY = Buffer.alloc(0);
function varint(value) {
  let rest = BigInt(value);
  const bytes = [];
  while (rest > 127n) {
    bytes.push(Number(rest & 127n) | 128);
    rest >>= 7n;
  }
  bytes.push(Number(rest));
  return Buffer.from(bytes);
}
function field(tag, value) {
  const bytes = Buffer.isBuffer(value) ? value : Buffer.from(value ?? '');
  return Buffer.concat([varint(tag * 8 + 2), varint(bytes.length), bytes]);
}
function integer(tag, value) {
  return Buffer.concat([varint(tag * 8), varint(value)]);
}
function timestamp(tag, epoch) {
  const bytes = Buffer.alloc(9);
  bytes[0] = tag * 8 + 1;
  bytes.writeBigUInt64LE(BigInt(Math.min(18446744073709, Math.max(0, Math.trunc(epoch)))) * 1000000n, 1);
  return bytes;
}
function anyValue(value) {
  if (typeof value === 'number') return integer(3, value);
  if (Array.isArray(value)) return field(5, Buffer.concat(value.map((item) => field(1, anyValue(item)))));
  return field(1, value);
}
function attribute(tag, name, value) {
  return field(tag, Buffer.concat([field(1, name), field(2, anyValue(value))]));
}
function encodeSpan(span) {
  return field(2, Buffer.concat([
    field(1, Buffer.from(span.traceId, 'hex')), field(2, Buffer.from(span.id, 'hex')),
    span.parentId ? field(4, Buffer.from(span.parentId, 'hex')) : EMPTY,
    field(5, span.name), integer(6, 1), timestamp(7, span.start), timestamp(8, span.end),
    ...Object.entries(span.attributes).flatMap(([key, value]) => value === undefined ? [] : [attribute(9, key, value)]),
    span.status ? field(15, Buffer.concat([field(2, span.status), integer(3, 2)])) : EMPTY,
  ]));
}
const SCOPE = field(1, Buffer.concat([field(1, NAME), field(2, VERSION)]));
const RESOURCE = field(1, attribute(1, 'service.name', NAME));
function requestBody(encoded) {
  return field(1, Buffer.concat([RESOURCE, field(2, Buffer.concat([SCOPE, ...encoded]))]));
}
function* uploadParts(spans, size) {
  const target = Math.min(size, 16 * MiB);
  let current = [];
  let encoded = [];
  let bytes = requestBody([]).length;
  for (const span of spans) {
    const value = encodeSpan(span);
    if (encoded.length && (encoded.length >= 1024 || bytes + value.length + 8 > target)) {
      yield { spans: current, body: requestBody(encoded) };
      current = [];
      encoded = [];
      bytes = requestBody([]).length;
    }
    bytes += value.length;
    current.push(span);
    encoded.push(value);
  }
  if (encoded.length) yield { spans: current, body: requestBody(encoded) };
}

function retryDelay(header, attempt) {
  if (header && /^\d+(?:\.\d+)?$/.test(header)) return Number(header) * 1000;
  const date = Date.parse(header ?? '');
  return Number.isFinite(date) ? Math.max(0, date - Date.now()) : Math.min(2000, 200 * 2 ** attempt);
}

async function send(body, config, deadline, held) {
  const url = new URL(config.host);
  if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password) throw Error('Invalid Traceroot host URL');
  url.pathname = url.pathname.replace(/\/$/, '') + '/api/v1/public/traces';
  url.search = '';
  url.hash = '';
  const compressed = gzipSync(body);
  if (compressed.length > 16 * MiB) throw Error('Traceroot upload exceeds 16 MiB');
  let attempt = 0;
  for (;;) {
    if (!held()) throw Error('Conversation lock lost');
    const left = deadline - Date.now();
    if (left <= 0) throw Error('Traceroot upload timed out');
    const response = await fetch(url, {
      method: 'POST', body: compressed, redirect: 'manual', signal: AbortSignal.timeout(left),
      headers: {
        authorization: `Bearer ${config.apiKey}`, 'content-type': 'application/x-protobuf', 'content-encoding': 'gzip',
        'x-traceroot-sdk-name': NAME, 'x-traceroot-sdk-version': VERSION,
      },
    });
    await response.body?.cancel();
    if (response.ok) return;
    const retry = retryDelay(response.headers.get('retry-after'), attempt++);
    if (![429, 502, 503, 504].includes(response.status) || Date.now() + retry >= deadline) {
      throw Error(`Traceroot upload failed (HTTP ${response.status})`);
    }
    await delay(retry);
  }
}

function fullTranscript(path) {
  if (basename(path) === 'transcript_full.jsonl' && !existsSync(path)) {
    const short = join(dirname(path), 'transcript.jsonl');
    if (existsSync(short)) return short;
  }
  if (basename(path) === 'transcript.jsonl') {
    const full = join(dirname(path), 'transcript_full.jsonl');
    if (existsSync(full)) return full;
  }
  return path;
}

function canonicalTranscript(path) {
  return basename(path) === 'transcript.jsonl' ? join(dirname(path), 'transcript_full.jsonl') : path;
}

function rootPaths(event) {
  const path = resolve(event.transcriptPath.replace(/^~(?=[/\\])/, homedir()));
  const root = text(event.rootConversationId);
  const conversation = event.conversationId;
  if (!root || root === conversation) return { root: conversation, path: canonicalTranscript(path) };
  const base = dirname(dirname(dirname(path)));
  if (basename(base) !== conversation || !/^[\w-]+$/.test(root)) return;
  return {
    root, path: join(dirname(base), root, '.system_generated', 'logs', 'transcript_full.jsonl'),
  };
}

function readChildTranscript(link, rootPath) {
  try {
    const path = fileURLToPath(link.logAbsoluteUri);
    const brain = dirname(dirname(dirname(dirname(rootPath))));
    const child = join(brain, link.conversationId);
    const log = join(child, '.system_generated', 'logs');
    if (dirname(path) !== log || !['transcript.jsonl', 'transcript_full.jsonl'].includes(basename(path))) return;
    const selected = fullTranscript(path);
    if (realpathSync(selected) !== join(realpathSync(brain), relative(brain, selected))) return;
    const body = readOptional(selected);
    if (body !== undefined) return { rows: parseTranscript(body), artifactDirectoryPath: child };
  } catch {}
}

function sidecars(path) {
  return {
    sent: path + '.traceroot-sent.json', lock: path + '.traceroot-lock',
    drain: path + '.traceroot-drain-lock', pending: path + '.traceroot-pending',
  };
}

function atomicWrite(path, value) {
  const tmp = `${path}.${randomUUID()}.tmp`;
  try {
    writeFileSync(tmp, JSON.stringify(value) + '\n', { mode: 0o600, flag: 'wx' });
    renameSync(tmp, path);
  } finally {
    try { rmSync(tmp, { force: true }); } catch {}
  }
}

function listing(directory) {
  try { return readdirSync(directory); }
  catch (error) { if (error.code === 'ENOENT') return []; throw error; }
}

function pidAlive(pid) {
  try { process.kill(pid, 0); return true; }
  catch (error) { return error.code === 'EPERM'; }
}

function staleOwner(path, name, staleMs) {
  const pid = Number(name.split('.')[0]);
  try { return Date.now() - statSync(path).mtimeMs > staleMs || (pid > 0 && !pidAlive(pid)); }
  catch (error) { if (error.code === 'ENOENT') return true; throw error; }
}

function tryLock(directory, staleMs = 30000) {
  // Move a populated directory into place. Removing only a stale owner's
  // unique entry and then the empty directory leaves any later owner intact.
  const owner = `${process.pid}.${randomUUID()}`;
  const stage = `${directory}.${owner}.tmp`;
  const marker = join(directory, owner);
  try {
    mkdirSync(stage, { mode: 0o700 });
    writeFileSync(join(stage, owner), '', { mode: 0o600 });
    try {
      renameSync(stage, directory);
    } catch (error) {
      if (!existsSync(directory)) {
        if (['EEXIST', 'ENOTEMPTY', 'EPERM'].includes(error.code)) return;
        throw error;
      }
      const owners = readdirSync(directory);
      if (owners.some((name) => !staleOwner(join(directory, name), name, staleMs))) return;
      for (const name of owners) {
        const path = join(directory, name);
        if (staleOwner(path, name, staleMs)) rmSync(path, { force: true });
      }
      try { rmdirSync(directory); } catch { return; }
      try { renameSync(stage, directory); } catch (error) {
        if (['EEXIST', 'ENOTEMPTY', 'EPERM'].includes(error.code)) return;
        throw error;
      }
    }
  } finally {
    try { rmSync(stage, { recursive: true, force: true }); } catch {}
  }
  const heartbeat = setInterval(() => {
    const now = new Date();
    try { utimesSync(marker, now, now); } catch {}
  }, 5000).unref();
  return {
    held: () => existsSync(marker),
    release() {
      clearInterval(heartbeat);
      try { rmSync(marker, { force: true }); } catch {}
      try { rmdirSync(directory); } catch {}
    },
  };
}

async function acquire(directory, until, allowUnlocked) {
  let contended = false;
  do {
    try {
      const lock = tryLock(directory);
      if (lock) return lock;
      contended = true;
    } catch (error) {
      if (!contended && allowUnlocked && !existsSync(directory)) return { held: () => true, release() {} };
    }
    if (Date.now() >= until) return;
    await delay(Math.min(100, until - Date.now()));
  } while (true);
}

function note(directory, event) {
  try {
    mkdirSync(directory, { recursive: true, mode: 0o700 });
    atomicWrite(join(directory, randomUUID() + '.json'), event);
    return true;
  } catch { return false; }
}

function pending(directory) {
  try {
    return listing(directory).flatMap((name) => {
      if (!/^[a-f0-9-]+\.json$/.test(name)) return [];
      const path = join(directory, name);
      const event = json(readOptional(path));
      return object(event) ? [{ event, path }] : [];
    });
  } catch { return []; }
}

function launchDrainer(path, event, paths, config) {
  if (!pending(paths.pending).length) return;
  try {
    const drainer = spawn(process.execPath, [fileURLToPath(import.meta.url), '--drain', path,
      event.rootConversationId || event.conversationId, event.cwd || ''], {
      detached: true, stdio: 'ignore', windowsHide: true,
    });
    drainer.on('error', () => debug(config, 'Could not start the conversation background process'));
    drainer.unref();
  } catch { debug(config, 'Could not start the conversation background process'); }
}

function fileState(path, config) {
  try {
    const saved = json(readOptional(path));
    if (object(saved)) {
      return {
        sent: new Set(array(saved.sent).filter((id) => typeof id === 'string')),
        stops: Object.assign(Object.create(null), object(saved.stops) ? saved.stops : {}),
      };
    }
  } catch { debug(config, 'Could not read the sent list'); }
  return { sent: new Set(), stops: Object.create(null) };
}

function saveState(path, state, config, held) {
  if (!held()) throw Error('Conversation lock lost');
  try { atomicWrite(path, { sent: [...state.sent], stops: state.stops }); }
  catch { debug(config, 'Could not write the sent list'); }
}

async function snapshot(path, event, state) {
  const until = Date.now() + 2000;
  do {
    const rows = parseTranscript(readFileSync(fullTranscript(path), 'utf8'));
    if (!stopped(event) || !normalStop(event.terminationReason)) return rows;
    const turns = collectTurns(rows, event, state, event.parent);
    const eligible = stopTurn(turns, event);
    const last = eligible?.models.at(-1);
    if (eligible !== turns.at(-1) || (last && !last.calls.length && text(last.row.content).trim()) ||
        Date.now() >= until) return rows;
    await delay(100);
  } while (true);
}

function rememberStop(rows, event, state, parent) {
  const turns = collectTurns(rows, event, state, parent);
  const own = state.stops[event.conversationId] = Object.assign(Object.create(null), state.stops[event.conversationId]);
  for (const turn of turns) {
    if (turn.reason) own[turn.id] = {
      reason: turn.reason,
      hadError: turn.failed || undefined,
      at: turn.models.at(-1)?.completedAt,
      lastPromptIndex: turn.prompts.at(-1).row.step_index,
    };
  }
  const ended = stopTurn(turns, event);
  if (ended && event.error) {
    const errors = state.stopErrors.get(event.conversationId) ?? new Map();
    errors.set(ended.id, event.error);
    state.stopErrors.set(event.conversationId, errors);
  }
}

async function serve(path, rootEvent, hooks, paths, config, lock, deadline) {
  const state = { ...fileState(paths.sent, config), stopErrors: new Map() };
  const events = hooks.map(({ event }) => event).sort((a, b) => a.at - b.at);
  let rows;
  for (const event of events.filter(stopped)) {
    if (event.conversationId === rootEvent.conversationId) {
      rows = await snapshot(path, event, state);
      rememberStop(rows, event, state);
    } else {
      const childStop = {
        reason: text(event.terminationReason) || 'finished',
        at: event.at,
        hadError: Boolean(event.error) || undefined,
      };
      const childState = state.stops[event.conversationId] = Object.assign(Object.create(null), state.stops[event.conversationId]);
      childState.events = [...array(childState.events).filter((item) => item.at !== childStop.at), childStop];
    }
    saveState(paths.sent, state, config, lock.held);
  }
  rows ??= parseTranscript(readFileSync(fullTranscript(path), 'utf8'));
  const opts = {
    ...rootEvent, ...config, hookEventName: '',
    artifactDirectoryPath: rootEvent.artifactDirectoryPath || dirname(dirname(dirname(path))),
    modelName: events.findLast(({ modelName }) => modelName)?.modelName,
    antigravityVersion: events.findLast(({ antigravityVersion }) => antigravityVersion)?.antigravityVersion,
    modelProvider: events.findLast(({ modelProvider }) => modelProvider)?.modelProvider,
    git: gitInfo(rootEvent.cwd), readChild: (link) => readChildTranscript(link, path),
  };
  const spans = buildSpans(rows, opts, state).filter((span) => !span.parentId || !state.sent.has(span.id));
  let failure;
  let delivered = 0;
  for (const part of uploadParts(spans, config.maxBytes)) {
    try {
      await send(part.body, config, Math.min(deadline, Date.now() + 10000), lock.held);
      for (const span of part.spans) if (span.parentId) state.sent.add(span.id);
      delivered += part.spans.length;
      saveState(paths.sent, state, config, lock.held);
    } catch (error) {
      failure ??= error;
      debug(config, error.message);
      if (!lock.held()) break;
    }
  }
  debug(config, `${rootEvent.conversationId} accepted ${delivered} of ${spans.length} spans`);
  if (failure) throw failure;
}

async function run(event, start, config) {
  const target = rootPaths(event);
  if (!target) return;
  const paths = sidecars(target.path);
  const rootEvent = { ...event, conversationId: target.root,
    artifactDirectoryPath: target.root === event.conversationId ? text(event.artifactDirectoryPath) : undefined };
  const lock = await acquire(paths.lock, start + 10000, true);
  if (!lock) {
    if (note(paths.pending, event)) launchDrainer(target.path, rootEvent, paths, config);
    else debug(config, 'Conversation lock busy and could not record pending work');
    return;
  }
  let hooks = [ { event }, ...pending(paths.pending) ];
  try {
    do {
      await serve(target.path, rootEvent, hooks, paths, config, lock, start + 27000);
      if (!lock.held()) throw Error('Conversation lock lost');
      for (const { path } of hooks) if (path) rmSync(path, { force: true });
      hooks = pending(paths.pending);
    } while (hooks.length && Date.now() < start + 15000);
  } catch (error) {
    if (!lock.held()) note(paths.pending, event);
    throw error;
  } finally {
    lock.release();
    launchDrainer(target.path, rootEvent, paths, config);
  }
}

async function drain(path, root, cwd) {
  const started = Date.now();
  const paths = sidecars(path);
  const config = settings(cwd);
  if (!config.enabled || !config.apiKey) return;
  const singleton = tryLock(paths.drain, 120000);
  if (!singleton) return;
  const hardStop = setTimeout(() => process.exit(0), 120000).unref();
  let retry = 1000;
  try {
    while (Date.now() < started + 90000 && pending(paths.pending).length) {
      const lock = await acquire(paths.lock, started + 90000, false);
      if (!lock) return;
      let failed = false;
      try {
        const hooks = pending(paths.pending);
        if (!hooks.length || Date.now() >= started + 90000) return;
        await serve(path, { conversationId: root, cwd }, hooks, paths, config, lock, started + 115000);
        if (!lock.held()) throw Error('Conversation lock lost');
        for (const hook of hooks) rmSync(hook.path, { force: true });
      } catch (error) {
        debug(config, error.message);
        failed = true;
      } finally { lock.release(); }
      if (failed) {
        await delay(Math.max(0, Math.min(retry, started + 90000 - Date.now())));
        retry = Math.min(15000, retry * 2);
      } else {
        retry = 1000;
      }
    }
  } finally {
    clearTimeout(hardStop);
    singleton.release();
  }
}

async function main() {
  const start = Date.now();
  let config = settings();
  try {
    const raw = readFileSync(0, 'utf8');
    if (!raw.trim()) return;
    const event = json(raw);
    if (!object(event)) throw Error('Invalid Antigravity hook input');
    const cwd = text(event.cwd) || text(array(event.workspacePaths)[0]);
    config = settings(cwd);
    debug(config, `${text(event.hookEventName)} ${text(event.conversationId)}`);
    if (!config.enabled || !config.apiKey) {
      debug(config, 'Tracing is disabled or no API key is configured');
      return;
    }
    if (!text(event.transcriptPath) || !/^[\w-]+$/.test(text(event.conversationId)) ||
        !['PostToolUse', 'Stop'].includes(event.hookEventName)) {
      debug(config, 'Missing transcript or conversation, or unsupported hook');
      return;
    }
    // Store only the fields needed to replay a handoff. Transcript data stays
    // in Antigravity's log and configuration remains in its original source.
    const hook = {
      at: start, cwd, conversationId: text(event.conversationId),
      rootConversationId: text(event.rootConversationId), transcriptPath: text(event.transcriptPath),
      artifactDirectoryPath: text(event.artifactDirectoryPath), hookEventName: text(event.hookEventName),
      terminationReason: text(event.terminationReason), modelName: text(event.modelName),
      promptHash: text(event.lastUserInput) ? hash(event.lastUserInput, 32) : undefined,
      antigravityVersion: text(event.antigravityVersion), modelProvider: text(event.modelProvider),
      error: config.apiKey ? text(event.error).replaceAll(config.apiKey, '[redacted]') : text(event.error),
    };
    await run(hook, start, config);
  } catch (error) {
    debug(config, error.message);
    if (config.failOnError) process.exitCode = 1;
  } finally {
    process.stdout.write('{}\n');
  }
}

if (process.argv[1] && existsSync(process.argv[1]) && realpathSync(process.argv[1]) === realpathSync(fileURLToPath(import.meta.url))) {
  if (process.argv[2] === '--drain') {
    try { await drain(process.argv[3], process.argv[4], process.argv[5]); } catch {}
  } else {
    await main();
  }
}
