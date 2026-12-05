import { setMaxListeners } from 'node:events';

export interface RunCancellation {
  readonly signal: AbortSignal;
  /** 130 after SIGINT, 143 after SIGTERM, 0 if never signalled. */
  readonly exitCode: number;
  /** Remove signal listeners and clear any fallback timer. */
  dispose(): void;
}

export interface SignalTarget {
  on(event: NodeJS.Signals, listener: (sig: NodeJS.Signals) => void): unknown;
  removeListener(event: NodeJS.Signals, listener: (sig: NodeJS.Signals) => void): unknown;
}

export interface InstallRunCancellationOptions {
  /** Called once on the first signal, before aborting. */
  onInterrupt?: (sig: NodeJS.Signals) => void;
  /** Called on a second signal, right before force-exiting. */
  onForceQuit?: (sig: NodeJS.Signals) => void;
  /** Test seam: process-like signal emitter (defaults to `process`). */
  target?: SignalTarget;
  /** Test seam: force-exit function (defaults to `process.exit`). */
  exit?: (code: number) => void;
}

/**
 * Install SIGINT/SIGTERM handlers for a one-shot CLI run (`do`, `sync`,
 * `create`, `demo`). First signal aborts the returned AbortSignal so the run
 * loop can tear down in-flight work, preserve touched files in a stash entry,
 * and roll back to the pre-run snapshot. A second signal force-quits at once
 * with 128 + signal number (130 for SIGINT, 143 for SIGTERM).
 */
export function installRunCancellation(opts: InstallRunCancellationOptions = {}): RunCancellation {
  const target: SignalTarget = opts.target ?? process;
  const exit = opts.exit ?? ((code: number) => process.exit(code));
  const controller = new AbortController();
  // Multi-turn runs attach per-turn listeners; avoid spurious MaxListeners warnings.
  setMaxListeners(0, controller.signal);

  let code = 0;

  const onSignal = (sig: NodeJS.Signals): void => {
    const sigCode = sig === 'SIGINT' ? 130 : 143;
    if (code) {
      opts.onForceQuit?.(sig);
      exit(sigCode);
      return;
    }
    code = sigCode;
    opts.onInterrupt?.(sig);
    controller.abort(new Error(`interrupted by ${sig}`));
  };

  target.on('SIGINT', onSignal);
  target.on('SIGTERM', onSignal);

  let disposed = false;
  return {
    signal: controller.signal,
    get exitCode() {
      return code;
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      target.removeListener('SIGINT', onSignal);
      target.removeListener('SIGTERM', onSignal);
    },
  };
}
