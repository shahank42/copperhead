import { spawn, type ChildProcess, type SpawnOptions } from 'node:child_process';
import { DEFAULT_HOOK_TIMEOUT_MS, type HookEvent, type HooksConfig } from '../config.js';
import { redactSecrets } from '../util/redact.js';

export type VerificationStatus = 'passed' | 'failed' | 'not_run';

export interface HookPayload {
  event: HookEvent;
  repoRoot: string;
  timestamp: string;
  command?: 'do' | 'create' | 'sync' | 'repl';
  model?: string;
  runId?: string;
  request?: string;
  outcome?: 'success' | 'refused' | 'failure';
  exitPath?: string;
  erc?: VerificationStatus;
  drc?: VerificationStatus;
  reason?: 'confirm' | 'budget-exhausted';
  prompt?: string;
}

export type HookContext = Omit<HookPayload, 'event' | 'repoRoot' | 'timestamp'>;
export type SpawnFn = (command: string, options: SpawnOptions) => ChildProcess;

export interface HookRunnerOptions {
  repoRoot: string;
  spawnFn?: SpawnFn;
  env?: NodeJS.ProcessEnv;
}

const SECRET_ENV_KEY = /(?:^|_)(?:API_KEY|TOKEN|SECRET|PASSWORD|PRIVATE_KEY)$/i;

export function verificationStatus(report: { ok: boolean } | null | undefined): VerificationStatus {
  return !report ? 'not_run' : report.ok ? 'passed' : 'failed';
}

function commandForEvent(config: HooksConfig, event: HookEvent): string | undefined {
  switch (event) {
    case 'turnStart': return config.turnStart;
    case 'turnEnd': return config.turnEnd;
    case 'waitingForInput': return config.waitingForInput;
    case 'sessionEnd': return config.sessionEnd;
    default: {
      const _exhaustive: never = event;
      return _exhaustive;
    }
  }
}

export function sanitizeHookEnv(baseEnv: NodeJS.ProcessEnv): NodeJS.ProcessEnv {
  const out: NodeJS.ProcessEnv = {};
  for (const [k, v] of Object.entries(baseEnv)) {
    if (v !== undefined && !SECRET_ENV_KEY.test(k) && redactSecrets(v) === v) out[k] = v;
  }
  return out;
}

function redactPayload(p: HookPayload): HookPayload {
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(p)) {
    if (v !== undefined) out[k] = typeof v === 'string' ? redactSecrets(v) : v;
  }
  return out as unknown as HookPayload;
}

function buildHookEnv(p: HookPayload, baseEnv: NodeJS.ProcessEnv): NodeJS.ProcessEnv {
  const env = sanitizeHookEnv(baseEnv);
  const fields: Record<string, string | undefined> = {
    COPPERHEAD_HOOK_EVENT: p.event,
    COPPERHEAD_REPO: p.repoRoot,
    COPPERHEAD_COMMAND: p.command,
    COPPERHEAD_MODEL: p.model,
    COPPERHEAD_RUN_ID: p.runId,
    COPPERHEAD_OUTCOME: p.outcome,
    COPPERHEAD_EXIT_PATH: p.exitPath,
    COPPERHEAD_ERC: p.erc,
    COPPERHEAD_DRC: p.drc,
    COPPERHEAD_WAIT_REASON: p.reason,
  };
  for (const [k, v] of Object.entries(fields)) if (v) env[k] = v;
  return env;
}

export class HookRunner {
  private readonly config: HooksConfig | undefined;
  private readonly repoRoot: string;
  private readonly spawnFn: SpawnFn;
  private readonly baseEnv: NodeJS.ProcessEnv;
  private readonly timeoutMs: number;
  private readonly pending = new Map<Promise<void>, () => void>();

  constructor(config: HooksConfig | undefined, opts: HookRunnerOptions) {
    this.config = config;
    this.repoRoot = opts.repoRoot;
    this.spawnFn = opts.spawnFn ?? ((cmd, spawnOpts) => spawn(cmd, spawnOpts));
    this.baseEnv = opts.env ?? process.env;
    this.timeoutMs =
      typeof config?.timeoutMs === 'number' && Number.isFinite(config.timeoutMs) && config.timeoutMs > 0
        ? config.timeoutMs
        : DEFAULT_HOOK_TIMEOUT_MS;
  }

  fire(event: HookEvent, context: HookContext = {}): void {
    const cmd = this.config ? commandForEvent(this.config, event) : undefined;
    if (!cmd) return;

    const payload = redactPayload({
      event,
      repoRoot: this.repoRoot,
      timestamp: new Date().toISOString(),
      ...context,
    });

    let child: ChildProcess;
    try {
      child = this.spawnFn(cmd, {
        shell: true,
        cwd: this.repoRoot,
        env: buildHookEnv(payload, this.baseEnv),
        stdio: ['pipe', 'ignore', 'ignore'],
      });
    } catch {
      return;
    }

    let refHandles = (): void => {};
    const done = new Promise<void>((resolve) => {
      let settled = false;
      const finish = (): void => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        resolve();
      };

      const timer = setTimeout(() => {
        try { child.kill('SIGTERM'); } catch { /* already exited */ }
        finish();
      }, this.timeoutMs);
      timer.unref?.();

      refHandles = () => {
        if (settled) return;
        child.ref?.();
        timer.ref?.();
      };

      child.once('error', finish);
      child.once('close', finish);
      if (child.stdin) {
        child.stdin.on('error', () => {});
        try { child.stdin.end(`${JSON.stringify(payload)}\n`); } catch { /* closed pipe */ }
      }
      child.unref?.();
    });

    this.pending.set(done, refHandles);
    void done.finally(() => { this.pending.delete(done); });
  }

  async flush(): Promise<void> {
    if (!this.pending.size) return;
    for (const ref of this.pending.values()) ref();
    await Promise.allSettled([...this.pending.keys()]);
  }
}
