import { describe, it, expect, vi } from 'vitest';
import { EventEmitter } from 'node:events';
import { existsSync } from 'node:fs';
import { chmod, readFile, rm, writeFile } from 'node:fs/promises';
import { PassThrough } from 'node:stream';
import path from 'node:path';
import { execa } from 'execa';
import { runAgentLoop } from '../src/agent/loop.js';
import type { ChatOpts, Msg, Provider, ToolSchema, Turn } from '../src/agent/types.js';
import { InteractiveRenderer, plainRenderer } from '../src/agent/render.js';
import { runRepl } from '../src/commands/repl.js';
import { installRunCancellation } from '../src/util/signals.js';
import { resetKicadCliCache } from '../src/kicad/cli.js';
import { isDirty, headCommit } from '../src/util/git.js';
import { runInit } from '../src/memory/scaffold.js';
import { tempFixtureRepo } from './helpers.js';

function emptyUsage() {
  return { inputTokens: 10, outputTokens: 5 };
}

/**
 * Set up a clean fixture repo with docs/ and .copperhead/config.json committed
 * so runAgentLoop's preflight passes and openspec propose/validate works.
 */
async function preparedRepo(): Promise<{ repo: string; cleanup: () => Promise<void> }> {
  const ctx = await tempFixtureRepo();
  await runInit({ repoRoot: ctx.repo, searchPath: '.', force: false, installHooks: false });
  await execa('git', ['add', '-A'], { cwd: ctx.repo });
  await execa('git', ['commit', '-q', '-m', 'init docs'], { cwd: ctx.repo });
  return ctx;
}

/** Standard propose + validate + write_file turns, then a custom final turn. */
function makeEditThenWaitProvider(
  onWaitTurn: (opts?: ChatOpts) => Promise<Turn>,
  opts: { onClose?: () => void; extraCallsOnEdit?: Array<{ id: string; name: string; args: Record<string, unknown> }> } = {},
): Provider {
  let step = 0;
  return {
    name: 'scripted',
    async chat(_messages: Msg[], _tools: ToolSchema[], chatOpts?: ChatOpts): Promise<Turn> {
      step++;
      if (step === 1) {
        return {
          text: 'proposing change',
          toolCalls: [
            {
              id: 'c1',
              name: 'propose_change',
              args: {
                id: 'interrupt-test',
                why: 'Test interrupt rollback.',
                what_changes: '- add docs/UNVERIFIED.md',
                tasks: '- [ ] write unverified doc',
              },
            },
          ],
          usage: emptyUsage(),
        };
      }
      if (step === 2) {
        return {
          text: 'validating change',
          toolCalls: [{ id: 'c2', name: 'validate_change', args: { id: 'interrupt-test' } }],
          usage: emptyUsage(),
        };
      }
      if (step === 3) {
        return {
          text: 'writing unverified file',
          toolCalls: [
            {
              id: 'c3',
              name: 'write_file',
              args: { path: 'docs/UNVERIFIED.md', content: '# Unverified\n\nhalf-done edit\n' },
            },
            ...(opts.extraCallsOnEdit ?? []),
          ],
          usage: emptyUsage(),
        };
      }
      return onWaitTurn(chatOpts);
    },
    async close() {
      opts.onClose?.();
    },
  };
}

describe('installRunCancellation', () => {
  it('aborts on first SIGINT and force-quits on second SIGINT', () => {
    const emitter = new EventEmitter();
    const exits: number[] = [];
    const interrupts: NodeJS.Signals[] = [];
    const forceQuits: NodeJS.Signals[] = [];

    const cancel = installRunCancellation({
      target: emitter,
      exit: (code) => exits.push(code),
      onInterrupt: (sig) => interrupts.push(sig),
      onForceQuit: (sig) => forceQuits.push(sig),
    });

    expect(cancel.signal.aborted).toBe(false);
    expect(cancel.exitCode).toBe(0);

    emitter.emit('SIGINT', 'SIGINT');
    expect(cancel.signal.aborted).toBe(true);
    expect(cancel.exitCode).toBe(130);
    expect(interrupts).toEqual(['SIGINT']);
    expect(exits).toEqual([]);

    emitter.emit('SIGINT', 'SIGINT');
    expect(forceQuits).toEqual(['SIGINT']);
    expect(exits).toEqual([130]);

    cancel.dispose();
    expect(emitter.listenerCount('SIGINT')).toBe(0);
    expect(emitter.listenerCount('SIGTERM')).toBe(0);
  });

  it('uses exit code 143 on SIGTERM', () => {
    const emitter = new EventEmitter();
    const exits: number[] = [];
    const cancel = installRunCancellation({ target: emitter, exit: (c) => exits.push(c) });

    emitter.emit('SIGTERM', 'SIGTERM');
    expect(cancel.signal.aborted).toBe(true);
    expect(cancel.exitCode).toBe(143);
    expect(exits).toEqual([]);

    emitter.emit('SIGTERM', 'SIGTERM');
    expect(exits).toEqual([143]);
    cancel.dispose();
  });
});

describe('InteractiveRenderer SIGINT isolation', () => {
  it('does not attach a process SIGINT handler', () => {
    const before = process.listenerCount('SIGINT');
    const fake = { write: () => true, columns: 80 };
    const r = new InteractiveRenderer(fake);
    expect(process.listenerCount('SIGINT')).toBe(before);
    r.finish('done');
  });
});

describe('runAgentLoop interrupt and rollback (#558)', () => {
  it('rolls back unverified edits, preserves work in a stash entry, and writes an aborted summary when interrupted mid-run', async () => {
    const { repo, cleanup } = await preparedRepo();
    try {
      const ac = new AbortController();
      const closed = vi.fn();
      const logs: string[] = [];

      // Provider ignores opts.signal (simulating a stalled/non-cooperative backend):
      // the loop must still unblock immediately, close the provider, and roll back.
      const provider = makeEditThenWaitProvider(
        () =>
          new Promise<Turn>(() => {
            // Confirm the unverified file is on disk before triggering Ctrl+C.
            expect(existsSync(path.join(repo, 'docs/UNVERIFIED.md'))).toBe(true);
            setImmediate(() => ac.abort(new Error('interrupted by SIGINT')));
          }),
        { onClose: closed },
      );

      const headBefore = await headCommit(repo);
      const res = await runAgentLoop({
        repoRoot: repo,
        request: 'add unverified doc',
        model: 'scripted',
        provider,
        signal: ac.signal,
        log: (l) => logs.push(l),
      });

      expect(res.outcome).toBe('failure');
      expect(res.exitPath).toBe('interrupted');
      expect(res.commit).toBeNull();
      expect(closed).toHaveBeenCalled();
      expect(await headCommit(repo)).toBe(headBefore);

      // Working tree is completely restored: no unverified file or openspec change left behind.
      expect(await isDirty(repo)).toBe(false);
      expect(existsSync(path.join(repo, 'docs/UNVERIFIED.md'))).toBe(false);
      expect(existsSync(path.join(repo, 'openspec/changes/interrupt-test'))).toBe(false);

      // Work was preserved in a git stash entry and is recoverable.
      const { stdout: stashList } = await execa('git', ['stash', 'list'], { cwd: repo });
      const runId = path.basename(res.transcriptDir);
      expect(stashList).toContain(`copperhead failed run ${runId}`);

      // Audit trail survived rollback and recorded the interrupt.
      const summary = await readFile(path.join(res.transcriptDir, 'summary.md'), 'utf8');
      expect(summary).toContain('- **Outcome:** aborted');
      expect(summary).toContain('- **Exit path:** interrupted');
      expect(logs.some((l) => l.includes('run interrupted'))).toBe(true);
      expect(logs.some((l) => l.includes('working tree restored to pre-run snapshot'))).toBe(true);
    } finally {
      await cleanup();
    }
  });

  it('restores pre-run uncommitted work under --allow-dirty while discarding agent edits', async () => {
    const { repo, cleanup } = await preparedRepo();
    try {
      // Pre-existing user work: one modified tracked file + one untracked file.
      const bomPath = path.join(repo, 'docs/BOM.md');
      const originalBom = await readFile(bomPath, 'utf8');
      await writeFile(bomPath, originalBom + '\n<!-- user draft -->\n', 'utf8');
      await writeFile(path.join(repo, 'USER_NOTES.md'), 'keep me\n', 'utf8');

      const ac = new AbortController();
      const provider = makeEditThenWaitProvider(
        () =>
          new Promise<Turn>(() => {
            setImmediate(() => ac.abort(new Error('interrupted by SIGINT')));
          }),
      );

      const res = await runAgentLoop({
        repoRoot: repo,
        request: 'edit with dirty tree',
        model: 'scripted',
        allowDirty: true,
        provider,
        signal: ac.signal,
        log: () => {},
      });

      expect(res.exitPath).toBe('interrupted');
      expect(existsSync(path.join(repo, 'docs/UNVERIFIED.md'))).toBe(false);
      expect(await readFile(bomPath, 'utf8')).toBe(originalBom + '\n<!-- user draft -->\n');
      expect(await readFile(path.join(repo, 'USER_NOTES.md'), 'utf8')).toBe('keep me\n');
    } finally {
      await cleanup();
    }
  });

  it('cancels promptly during a 429 retry backoff sleep without waiting out retry-after', async () => {
    const { repo, cleanup } = await preparedRepo();
    try {
      const ac = new AbortController();
      let calls = 0;
      const provider: Provider = {
        name: 'scripted',
        async chat(): Promise<Turn> {
          calls++;
          setTimeout(() => ac.abort(new Error('interrupted by SIGINT')), 30);
          const err = Object.assign(new Error('rate limited'), {
            status: 429,
            headers: { 'retry-after': '60' },
          });
          throw err;
        },
      };

      const t0 = Date.now();
      const res = await runAgentLoop({
        repoRoot: repo,
        request: 'rate limited run',
        model: 'scripted',
        provider,
        signal: ac.signal,
        log: () => {},
      });
      const elapsed = Date.now() - t0;

      expect(res.exitPath).toBe('interrupted');
      expect(calls).toBe(1);
      expect(elapsed).toBeLessThan(3000);
      expect(await isDirty(repo)).toBe(false);
      // Nothing was written, so no empty stash entry was created.
      const { stdout: stashList } = await execa('git', ['stash', 'list'], { cwd: repo });
      expect(stashList.trim()).toBe('');
    } finally {
      await cleanup();
    }
  });

  it('does not dispatch remaining tool calls in a turn when interrupted during a write, and rolls back cleanly', async () => {
    const { repo, cleanup } = await preparedRepo();
    try {
      const ac = new AbortController();
      // Abort right as the turn's tool calls begin executing (after turn 3 returns
      // two write_file calls: docs/UNVERIFIED.md and docs/SECOND.md).
      let step = 0;
      const provider: Provider = {
        name: 'scripted',
        async chat(): Promise<Turn> {
          step++;
          if (step === 1) {
            return {
              text: 'propose',
              toolCalls: [
                {
                  id: 'c1',
                  name: 'propose_change',
                  args: {
                    id: 'mid-write',
                    why: 'Test mid-write interrupt.',
                    what_changes: '- write two files',
                    tasks: '- [ ] write two files',
                  },
                },
              ],
              usage: emptyUsage(),
            };
          }
          if (step === 2) {
            return {
              text: 'validate',
              toolCalls: [{ id: 'c2', name: 'validate_change', args: { id: 'mid-write' } }],
              usage: emptyUsage(),
            };
          }
          // Abort immediately after the first write_file completes via renderer hook.
          return {
            text: 'write two files',
            toolCalls: [
              { id: 'c3', name: 'write_file', args: { path: 'docs/UNVERIFIED.md', content: 'first\n' } },
              { id: 'c4', name: 'write_file', args: { path: 'docs/SECOND.md', content: 'second\n' } },
            ],
            usage: emptyUsage(),
          };
        },
      };

      const dispatched: string[] = [];
      const base = plainRenderer(() => {});
      const renderer = {
        ...base,
        toolResult(name: string, firstLine: string, ok?: boolean) {
          dispatched.push(name);
          if (name === 'write_file') ac.abort(new Error('interrupted by SIGINT'));
          base.toolResult(name, firstLine, ok);
        },
      };

      const res = await runAgentLoop({
        repoRoot: repo,
        request: 'write two files',
        model: 'scripted',
        provider,
        renderer,
        signal: ac.signal,
      });

      expect(res.exitPath).toBe('interrupted');
      // Only the first write_file ran; the second was skipped once aborted.
      expect(dispatched.filter((n) => n === 'write_file')).toEqual(['write_file']);
      expect(existsSync(path.join(repo, 'docs/UNVERIFIED.md'))).toBe(false);
      expect(existsSync(path.join(repo, 'docs/SECOND.md'))).toBe(false);
      expect(await isDirty(repo)).toBe(false);
    } finally {
      await cleanup();
    }
  });

  it('cancels an in-flight kicad-cli verification (run_erc) and rolls back unverified edits', async () => {
    const { repo, cleanup } = await preparedRepo();
    const prevKicad = process.env.COPPERHEAD_KICAD_CLI;
    // Fake kicad-cli outside the repo: answer version probes immediately, but
    // sleep on ERC so the abort signal has to terminate the in-flight check.
    const fakeBin = path.join(path.dirname(repo), `fake-kicad-${Date.now()}.sh`);
    await writeFile(
      fakeBin,
      '#!/bin/sh\nif [ "$1" = "version" ] || [ "$1" = "--version" ]; then echo "9.0.0"; exit 0; fi\nexec sleep 30\n',
      'utf8',
    );
    await chmod(fakeBin, 0o755);
    process.env.COPPERHEAD_KICAD_CLI = fakeBin;
    resetKicadCliCache();

    try {
      const ac = new AbortController();
      const provider = makeEditThenWaitProvider(
        async () => {
          setTimeout(() => ac.abort(new Error('interrupted by SIGINT')), 150);
          return {
            text: 'running ERC',
            toolCalls: [{ id: 'c4', name: 'run_erc', args: {} }],
            usage: emptyUsage(),
          };
        },
      );

      const t0 = Date.now();
      const res = await runAgentLoop({
        repoRoot: repo,
        request: 'interrupt during ERC',
        model: 'scripted',
        provider,
        signal: ac.signal,
        log: () => {},
      });
      const elapsed = Date.now() - t0;

      expect(res.exitPath).toBe('interrupted');
      // Must terminate the 30s sleep subprocess promptly rather than waiting it out.
      expect(elapsed).toBeLessThan(5000);
      expect(existsSync(path.join(repo, 'docs/UNVERIFIED.md'))).toBe(false);
      expect(await isDirty(repo)).toBe(false);
    } finally {
      if (prevKicad === undefined) delete process.env.COPPERHEAD_KICAD_CLI;
      else process.env.COPPERHEAD_KICAD_CLI = prevKicad;
      resetKicadCliCache();
      await rm(fakeBin, { force: true }).catch(() => {});
      await cleanup();
    }
  });
});

describe('runRepl Ctrl+C during an active run (#558)', () => {
  it('interrupts the run, rolls back unverified edits, and returns to the REPL prompt instead of exiting', async () => {
    const { repo, cleanup } = await preparedRepo();
    const exitSpy = vi.spyOn(process, 'exit').mockImplementation((() => {
      throw new Error('unexpected process.exit');
    }) as never);

    try {
      const input = new PassThrough();
      const output = new PassThrough();
      (input as unknown as { isTTY: boolean }).isTTY = true;
      (output as unknown as { isTTY: boolean }).isTTY = true;
      const lines: string[] = [];

      let waitingForInterrupt!: () => void;
      const runInFlight = new Promise<void>((r) => {
        waitingForInterrupt = r;
      });

      const replPromise = runRepl({
        repoRoot: repo,
        model: 'scripted',
        modelSource: 'flag',
        version: '0.14.0',
        kicadCliVersion: '9.0.0',
        renderer: plainRenderer((l) => lines.push(l)),
        log: (l) => lines.push(l),
        input,
        output,
        runRequest: (request, log, renderer, signal) =>
          runAgentLoop({
            repoRoot: repo,
            request,
            model: 'scripted',
            provider: makeEditThenWaitProvider(
              () =>
                new Promise<Turn>(() => {
                  waitingForInterrupt();
                }),
            ),
            ...(log ? { log } : {}),
            ...(renderer ? { renderer } : {}),
            ...(signal ? { signal } : {}),
          }),
      });

      // Submit a request at the REPL prompt.
      setTimeout(() => input.write('write an unverified file\r'), 20);
      await runInFlight;

      // File is on disk mid-run; press Ctrl+C (SIGINT).
      expect(existsSync(path.join(repo, 'docs/UNVERIFIED.md'))).toBe(true);
      process.emit('SIGINT', 'SIGINT');

      // Wait for rollback + return to prompt, then quit cleanly.
      await new Promise((r) => setTimeout(r, 300));
      input.write('/quit\r');

      const res = await replPromise;
      expect(res.ok).toBe(true);
      expect(res.turns).toBe(1);
      expect(exitSpy).not.toHaveBeenCalled();

      // Working tree is clean and work is preserved in stash.
      expect(await isDirty(repo)).toBe(false);
      expect(existsSync(path.join(repo, 'docs/UNVERIFIED.md'))).toBe(false);
      const { stdout: stashList } = await execa('git', ['stash', 'list'], { cwd: repo });
      expect(stashList).toContain('copperhead failed run');
      expect(lines.some((l) => l.includes('rolling back to pre-run snapshot'))).toBe(true);
      expect(lines.some((l) => l.includes('run interrupted'))).toBe(true);
    } finally {
      exitSpy.mockRestore();
      await cleanup();
    }
  });

  it('force-quits with exit code 130 on a second Ctrl+C while rollback is in flight', async () => {
    const { repo, cleanup } = await preparedRepo();
    const exitCodes: number[] = [];
    const exitSpy = vi.spyOn(process, 'exit').mockImplementation(((code?: number) => {
      exitCodes.push(code ?? 0);
      return undefined as never;
    }) as never);

    try {
      const input = new PassThrough();
      const output = new PassThrough();
      (input as unknown as { isTTY: boolean }).isTTY = true;
      (output as unknown as { isTTY: boolean }).isTTY = true;
      const lines: string[] = [];

      let runStarted!: () => void;
      const started = new Promise<void>((r) => {
        runStarted = r;
      });
      let finishRun!: () => void;
      const done = new Promise<void>((r) => {
        finishRun = r;
      });

      const replPromise = runRepl({
        repoRoot: repo,
        model: 'scripted',
        modelSource: 'flag',
        version: '0.14.0',
        kicadCliVersion: '9.0.0',
        renderer: plainRenderer((l) => lines.push(l)),
        log: (l) => lines.push(l),
        input,
        output,
        runRequest: async (_request, _log, _renderer, signal) => {
          runStarted();
          // Simulate rollback taking time after first abort.
          await done;
          expect(signal?.aborted).toBe(true);
          return { outcome: 'failure' as const, exitPath: 'interrupted' as const };
        },
      });

      setTimeout(() => input.write('slow rollback\r'), 20);
      await started;

      // First Ctrl+C initiates rollback without exiting.
      process.emit('SIGINT', 'SIGINT');
      expect(exitCodes).toEqual([]);

      // Second Ctrl+C while rollback is still in flight force-quits with 130.
      process.emit('SIGINT', 'SIGINT');
      expect(exitCodes).toEqual([130]);

      finishRun();
      await new Promise((r) => setTimeout(r, 50));
      input.write('/quit\r');
      await replPromise;
    } finally {
      exitSpy.mockRestore();
      await cleanup();
    }
  });
});
