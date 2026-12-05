import { describe, it, expect, vi } from 'vitest';
import { EventEmitter } from 'node:events';
import { PassThrough } from 'node:stream';
import type { ChildProcess, SpawnOptions } from 'node:child_process';
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { loadConfig, userConfigPath } from '../src/config.js';
import { HookRunner, sanitizeHookEnv, verificationStatus, type HookPayload, type SpawnFn } from '../src/agent/hooks.js';
import { runAgentLoop } from '../src/agent/loop.js';
import type { Provider, Turn } from '../src/agent/types.js';
import { runRepl } from '../src/commands/repl.js';
import { plainRenderer } from '../src/agent/render.js';
import { tempFixtureRepo } from './helpers.js';

interface SpawnCall {
  cmd: string;
  options: SpawnOptions;
  stdinText: string;
  child: FakeChild;
}

class FakeChild extends EventEmitter {
  stdin = new PassThrough();
  killed = false;
  killSignal: NodeJS.Signals | undefined;
  unreffed = false;
  reffed = false;
  kill(signal?: NodeJS.Signals): boolean {
    this.killed = true;
    this.killSignal = signal;
    return true;
  }
  unref(): this { this.unreffed = true; return this; }
  ref(): this { this.reffed = true; return this; }
}

function mockSpawn(opts: { autoClose?: boolean; exitCode?: number } = {}) {
  const calls: SpawnCall[] = [];
  const spawnFn: SpawnFn = (cmd, options) => {
    const child = new FakeChild();
    const record: SpawnCall = { cmd, options, stdinText: '', child };
    calls.push(record);
    child.stdin.on('data', (chunk: Buffer) => { record.stdinText += chunk.toString('utf8'); });
    if (opts.autoClose ?? true) queueMicrotask(() => child.emit('close', opts.exitCode ?? 0, null));
    return child as unknown as ChildProcess;
  };
  return { spawnFn, calls };
}

function scriptedProvider(turns: Turn[]): Provider {
  let i = 0;
  return {
    name: 'openai',
    async chat() {
      const next = turns[i++];
      if (!next) throw new Error('scriptedProvider exhausted');
      return next;
    },
  };
}

const usage = { inputTokens: 10, outputTokens: 5 };

describe('hooks config', () => {
  it('resolves userConfigPath and merges user + repo hooks (repo overrides or clears)', async () => {
    expect(userConfigPath({ COPPERHEAD_USER_CONFIG: '/c/h.json' })).toBe('/c/h.json');
    expect(userConfigPath({ XDG_CONFIG_HOME: '/xdg', HOME: '/h' })).toBe(path.join('/xdg', 'copperhead', 'config.json'));

    const dir = await mkdtemp(path.join(tmpdir(), 'copperhead-hooks-cfg-'));
    try {
      const userFile = path.join(dir, 'user.json');
      const repo = path.join(dir, 'repo');
      await mkdir(path.join(repo, '.copperhead'), { recursive: true });
      await writeFile(userFile, JSON.stringify({
        hooks: { turnStart: 'u-start', turnEnd: 'u-end', waitingForInput: 'u-wait', sessionEnd: 'u-bye', timeoutMs: 3000 },
      }));
      // Repo without config.json inherits user hooks.
      expect((await loadConfig(repo, { COPPERHEAD_USER_CONFIG: userFile })).hooks).toEqual({
        turnStart: 'u-start', turnEnd: 'u-end', waitingForInput: 'u-wait', sessionEnd: 'u-bye', timeoutMs: 3000,
      });
      // Repo overrides turnEnd and clears waitingForInput/sessionEnd.
      await writeFile(path.join(repo, '.copperhead', 'config.json'), JSON.stringify({
        hooks: { turnEnd: 'r-end', waitingForInput: '', sessionEnd: null },
      }));
      expect((await loadConfig(repo, { COPPERHEAD_USER_CONFIG: userFile })).hooks).toEqual({
        turnStart: 'u-start', turnEnd: 'r-end', timeoutMs: 3000,
      });
      // Malformed user config is ignored.
      await writeFile(userFile, '{bad');
      expect((await loadConfig(repo, { COPPERHEAD_USER_CONFIG: userFile })).hooks).toEqual({ turnEnd: 'r-end' });
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });
});

describe('HookRunner', () => {
  it('passes COPPERHEAD_* env vars + redacted JSON stdin and strips credential env vars', async () => {
    const { spawnFn, calls } = mockSpawn();
    const runner = new HookRunner({ turnEnd: 'notify done' }, {
      repoRoot: '/tmp/board',
      spawnFn,
      env: {
        PATH: '/usr/bin',
        TMUX: '/tmp/tmux,1,0',
        OPENAI_API_KEY: 'sk-secret-openai-1234567890',
        CLAUDE_CODE_OAUTH_TOKEN: 'oauth-token',
        CUSTOM_BEARER: 'Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9',
      },
    });

    runner.fire('turnStart'); // unconfigured -> ignored
    expect(calls).toHaveLength(0);

    runner.fire('turnEnd', {
      command: 'do',
      model: 'gpt-5',
      runId: 'run-1',
      request: 'use sk-proj-abc1234567890xyz',
      outcome: 'success',
      exitPath: 'done',
      erc: 'passed',
      drc: 'not_run',
    });
    await runner.flush();

    expect(calls).toHaveLength(1);
    const { cmd, options, stdinText, child } = calls[0]!;
    expect(cmd).toBe('notify done');
    expect(options.shell).toBe(true);
    expect(options.stdio).toEqual(['pipe', 'ignore', 'ignore']);
    expect(child.unreffed).toBe(true);
    expect(child.reffed).toBe(true);

    const env = options.env as Record<string, string>;
    expect(env.PATH).toBe('/usr/bin');
    expect(env.TMUX).toBe('/tmp/tmux,1,0');
    expect(env.OPENAI_API_KEY).toBeUndefined();
    expect(env.CLAUDE_CODE_OAUTH_TOKEN).toBeUndefined();
    expect(env.CUSTOM_BEARER).toBeUndefined();
    expect(env.COPPERHEAD_HOOK_EVENT).toBe('turnEnd');
    expect(env.COPPERHEAD_ERC).toBe('passed');
    expect(env.COPPERHEAD_DRC).toBe('not_run');

    const payload = JSON.parse(stdinText) as HookPayload;
    expect(payload.request).toBe('use [REDACTED]');
    expect(payload.outcome).toBe('success');
    expect(sanitizeHookEnv({ PATH: '/bin', GROQ_API_KEY: 'gsk_123456789012345678901234' })).toEqual({ PATH: '/bin' });
    expect(verificationStatus(null)).toBe('not_run');
    expect(verificationStatus({ ok: true })).toBe('passed');
    expect(verificationStatus({ ok: false })).toBe('failed');
  });

  it('kills hung hooks at timeoutMs and ignores spawn/exit errors', async () => {
    vi.useFakeTimers();
    try {
      const { spawnFn, calls } = mockSpawn({ autoClose: false });
      const runner = new HookRunner({ turnStart: 'sleep 99', timeoutMs: 200 }, { repoRoot: '/tmp/b', spawnFn });
      runner.fire('turnStart');
      const flushed = runner.flush();
      await vi.advanceTimersByTimeAsync(200);
      await flushed;
      expect(calls[0]!.child.killed).toBe(true);
      expect(calls[0]!.child.killSignal).toBe('SIGTERM');
    } finally {
      vi.useRealTimers();
    }

    const throwingRunner = new HookRunner({ turnStart: 'bad' }, {
      repoRoot: '/tmp/b',
      spawnFn: () => { throw new Error('ENOENT'); },
    });
    expect(() => throwingRunner.fire('turnStart')).not.toThrow();

    const { spawnFn: failSpawn } = mockSpawn({ exitCode: 2 });
    const exitRunner = new HookRunner({ turnEnd: 'exit 2' }, { repoRoot: '/tmp/b', spawnFn: failSpawn });
    exitRunner.fire('turnEnd');
    await expect(exitRunner.flush()).resolves.toBeUndefined();
  });
});

describe('event wiring', () => {
  it('fires turnStart and turnEnd on refusal from runAgentLoop', async () => {
    const { repo, cleanup } = await tempFixtureRepo();
    try {
      const { spawnFn, calls } = mockSpawn();
      const hooks = new HookRunner({ turnStart: 'h-start', turnEnd: 'h-end' }, { repoRoot: repo, spawnFn });
      const provider = scriptedProvider([{
        text: '',
        toolCalls: [{ id: 'c1', name: 'finish', args: { outcome: 'refuse', summary: 'over budget' } }],
        usage,
      }]);
      const res = await runAgentLoop({ repoRoot: repo, request: 'add load', model: 'gpt-5', provider, hooks, log: () => {}, meta: { command: 'do' } });
      await hooks.flush();

      expect(res.outcome).toBe('refused');
      expect(calls.map((c) => c.cmd)).toEqual(['h-start', 'h-end']);
      expect((JSON.parse(calls[1]!.stdinText) as HookPayload).exitPath).toBe('refused');
    } finally {
      await cleanup();
    }
  });

  it('fires waitingForInput on budget exhaustion and interactive confirm', async () => {
    const { repo, cleanup } = await tempFixtureRepo();
    try {
      const { spawnFn, calls } = mockSpawn();
      const hooks = new HookRunner(
        { turnStart: 'h-start', waitingForInput: 'h-wait', turnEnd: 'h-end' },
        { repoRoot: repo, spawnFn },
      );

      // Budget exhaustion -> decline
      const r1 = await runAgentLoop({
        repoRoot: repo, request: 'inspect', model: 'gpt-5', maxTurns: 1,
        provider: scriptedProvider([{ text: 'thinking', toolCalls: [], usage }]),
        hooks, onBudgetExhausted: async () => 0, log: () => {}, meta: { command: 'do' },
      });
      await hooks.flush();
      expect(r1.exitPath).toBe('turn-budget-exhausted');
      expect(calls.map((c) => c.cmd)).toEqual(['h-start', 'h-wait', 'h-end']);
      expect((JSON.parse(calls[1]!.stdinText) as HookPayload).reason).toBe('budget-exhausted');

      // Interactive proposal approval -> done
      calls.length = 0;
      const r2 = await runAgentLoop({
        repoRoot: repo, request: 'propose', model: 'gpt-5', interactive: true, confirm: async () => true,
        provider: scriptedProvider([
          {
            text: '',
            toolCalls: [
              { id: 'c1', name: 'propose_change', args: { id: 'hook-test', why: 'test', what_changes: '- none', tasks: '- [ ] ok' } },
              { id: 'c2', name: 'validate_change', args: {} },
            ],
            usage,
          },
          { text: '', toolCalls: [{ id: 'c3', name: 'finish', args: { outcome: 'done', summary: 'ok' } }], usage },
        ]),
        hooks, log: () => {}, meta: { command: 'do' },
      });
      await hooks.flush();
      expect(r2.outcome).toBe('success');
      expect(calls.map((c) => c.cmd)).toEqual(['h-start', 'h-wait', 'h-end']);
      expect((JSON.parse(calls[1]!.stdinText) as HookPayload).reason).toBe('confirm');
      expect((JSON.parse(calls[2]!.stdinText) as HookPayload).outcome).toBe('success');
    } finally {
      await cleanup();
    }
  });

  it('fires sessionEnd on REPL /quit and non-TTY seed exit', async () => {
    const { spawnFn, calls } = mockSpawn();
    const hooks = new HookRunner({ sessionEnd: 'h-bye' }, { repoRoot: '/tmp/repo', spawnFn });
    const base = {
      repoRoot: '/tmp/repo', model: 'gpt-5', modelSource: 'flag' as const, version: '0.14.0', kicadCliVersion: '10.0.0',
      renderer: plainRenderer(() => {}), log: () => {}, hooks,
      runRequest: vi.fn(async () => ({ outcome: 'success' as const })),
    };

    const input = new PassThrough();
    const output = new PassThrough();
    (input as unknown as { isTTY: boolean }).isTTY = true;
    (output as unknown as { isTTY: boolean }).isTTY = true;
    const p = runRepl({ ...base, input, output });
    await new Promise((r) => setTimeout(r, 20));
    input.write('/quit\r');
    expect((await p).ok).toBe(true);

    const seedRes = await runRepl({ ...base, seed: 'check', input: new PassThrough(), output: new PassThrough() });
    expect(seedRes.ok).toBe(true);
    expect(calls.map((c) => c.cmd)).toEqual(['h-bye', 'h-bye']);
    expect((JSON.parse(calls[0]!.stdinText) as HookPayload).command).toBe('repl');
  });
});
