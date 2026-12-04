import assert from 'node:assert/strict';
import { EventEmitter, once } from 'node:events';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { setImmediate } from 'node:timers/promises';
import test from 'node:test';
import { createRealtimeTranscriptionWebSocketSession } from 'openclaw/plugin-sdk/realtime-transcription-session';
import { WebSocketServer } from 'ws';
import plugin from '../src/index.mjs';

const token = 'synthetic-worker-token';
const frame = Buffer.from([0x7f, 0xff]);
const nextFrame = Buffer.from([0xff, 0x7f]);

async function workerFixture(t, { ready: initialReady = false, announceSession = true } = {}) {
  const stateDir = fs.mkdtempSync(path.join(os.tmpdir(), 'parakeet-startup-'));
  const model = path.join(stateDir, 'model');
  const venv = path.join(stateDir, 'venv', process.platform === 'win32' ? 'Scripts' : 'bin');
  fs.mkdirSync(model);
  fs.mkdirSync(venv, { recursive: true });
  fs.writeFileSync(path.join(venv, process.platform === 'win32' ? 'python.exe' : 'python'), '');
  const worker = new WebSocketServer({ host: '127.0.0.1', port: 0 });
  let session;
  t.after(async () => {
    session?.close();
    for (const ws of worker.clients) ws.terminate();
    await new Promise(resolve => worker.close(resolve));
    await setImmediate();
    fs.rmSync(stateDir, { recursive: true, force: true });
  });
  await once(worker, 'listening');
  const { port } = worker.address();
  fs.writeFileSync(path.join(stateDir, 'worker.json'), JSON.stringify({
    pid: process.pid, port, token, model,
  }));

  let ready = initialReady;
  let loadError = null;
  const probe = Promise.withResolvers();
  const received = [];
  const messages = new EventEmitter();
  let commits = 0;
  const opened = Promise.withResolvers();
  const closed = Promise.withResolvers();
  let socketAttempts = 0;
  const realRequest = http.request;
  t.mock.method(http, 'request', (options, ...args) => {
    if (options?.path === '/realtime') socketAttempts++;
    if (options?.path !== '/health' || options.port !== port) return realRequest(options, ...args);
    const request = new EventEmitter();
    request.destroy = error => request.emit('error', error);
    request.end = () => queueMicrotask(() => {
      const response = new EventEmitter();
      response.statusCode = options.headers.Authorization === 'Bearer ' + token ? 200 : 401;
      args[0](response);
      response.emit('data', Buffer.from(JSON.stringify({
        ready, loading: !ready && !loadError, error: loadError, model,
      })));
      response.emit('end');
      request.emit('close');
      probe.resolve();
    });
    return request;
  });
  worker.on('connection', (ws, request) => {
    if (!ready || request.url !== '/realtime' || request.headers.authorization !== 'Bearer ' + token) {
      ws.close(1008);
      return;
    }
    ws.on('message', data => {
      const message = JSON.parse(data.toString());
      if (message.audio_base_64) {
        received.push(message.audio_base_64);
        messages.emit('audio');
      }
      if (message.commit) {
        commits++;
        ws.send(JSON.stringify({ message_type: 'committed_transcript', text: '' }));
      }
    });
    ws.once('close', closed.resolve);
    opened.resolve();
    if (announceSession) ws.send(JSON.stringify({ message_type: 'session_started' }));
  });

  const errors = [];
  plugin.register({
    id: plugin.id,
    pluginConfig: { stateDir, model },
    registerService() {},
    registerMediaUnderstandingProvider() {},
    registerRealtimeTranscriptionProvider(factory) {
      const provider = factory({ createRealtimeTranscriptionWebSocketSession });
      session = provider.createSession({ onError: error => errors.push(error.message) });
    },
    session: { controls: { registerSessionAction() {} } },
  });
  return {
    session, errors, opened: opened.promise,
    async receive(count) {
      while (received.length < count) await once(messages, 'audio');
      return received;
    },
    async waitForLoadingProbe() {
      await probe.promise;
      await setImmediate();
    },
    markReady() { ready = true; },
    failLoading(message) { loadError = message; },
    async finish() {
      session.close();
      await closed.promise;
      assert.equal(commits, 1);
    },
    get socketAttempts() { return socketAttempts; },
  };
}

async function assertColdDictation(t, readyAfterMs) {
  const worker = await workerFixture(t);
  t.mock.timers.enable({ apis: ['Date', 'setTimeout'] });
  const connected = worker.session.connect();
  worker.session.sendAudio(frame);
  await worker.waitForLoadingProbe();
  worker.session.sendAudio(nextFrame);
  t.mock.timers.tick(readyAfterMs);
  worker.markReady();

  await connected;
  assert.equal(worker.session.isConnected(), true);
  assert.deepEqual(await worker.receive(2), [frame.toString('base64'), nextFrame.toString('base64')]);
  assert.deepEqual(worker.errors, []);
  await worker.finish();
}

test('first dictation connects and delivers queued audio when a listening worker becomes ready after 11 seconds', { timeout: 5000 }, t => assertColdDictation(t, 11_000));

test('a worker that becomes ready before the handshake deadline delivers queued audio', { timeout: 5000 }, t => assertColdDictation(t, 9_000));

test('a warm worker accepts dictation immediately', { timeout: 5000 }, async t => {
  const worker = await workerFixture(t, { ready: true });
  await worker.session.connect();
  worker.session.sendAudio(frame);
  assert.deepEqual(await worker.receive(1), [frame.toString('base64')]);
  assert.equal(worker.socketAttempts, 1);
  assert.deepEqual(worker.errors, []);
  await worker.finish();
});

test('a warm worker that never acknowledges the session still hits the normal handshake timeout', { timeout: 5000 }, async t => {
  const worker = await workerFixture(t, { ready: true, announceSession: false });
  t.mock.timers.enable({ apis: ['Date', 'setTimeout'] });
  const connected = worker.session.connect();
  await worker.opened;
  t.mock.timers.tick(10_001);

  await assert.rejects(connected, /Parakeet local worker connection timeout/);
  assert.equal(worker.session.isConnected(), false);
});

test('closing while the worker loads does not open a stale dictation or replay queued audio', { timeout: 5000 }, async t => {
  const worker = await workerFixture(t);
  t.mock.timers.enable({ apis: ['Date', 'setTimeout'] });
  const connected = worker.session.connect();
  worker.session.sendAudio(frame);
  await worker.waitForLoadingProbe();
  worker.session.close();
  await connected;
  worker.markReady();
  t.mock.timers.tick(11_000);
  await setImmediate();

  assert.equal(worker.session.isConnected(), false);
  assert.equal(worker.socketAttempts, 0);
  assert.deepEqual(worker.errors, []);
});

test('model startup failure is surfaced before connecting', { timeout: 5000 }, async t => {
  const worker = await workerFixture(t);
  t.mock.timers.enable({ apis: ['Date', 'setTimeout'] });
  const connected = worker.session.connect();
  const rejection = assert.rejects(connected, /fixture model failed to load/);
  await worker.waitForLoadingProbe();
  worker.failLoading('fixture model failed to load');
  t.mock.timers.tick(500);

  await rejection;
  assert.equal(worker.session.isConnected(), false);
  assert.equal(worker.socketAttempts, 0);
  assert.deepEqual(worker.errors, ['fixture model failed to load']);
});

test('a worker that never becomes ready has a bounded failure and never connects', { timeout: 5000 }, async t => {
  const worker = await workerFixture(t);
  t.mock.timers.enable({ apis: ['Date', 'setTimeout'] });
  const connected = worker.session.connect();
  const rejection = assert.rejects(connected, /timed out|timeout/i);
  await worker.waitForLoadingProbe();
  t.mock.timers.tick(215_000);

  await rejection;
  assert.equal(worker.session.isConnected(), false);
  assert.equal(worker.socketAttempts, 0);
  assert.match(worker.errors.join('\n'), /timed out|timeout/i);
});
