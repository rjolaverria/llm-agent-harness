import { agentLoop, type AgentLoopAbortSignal, type AgentLoopErrorAction } from 'llm-agent-loop';
import type { ModelOutcome, ProviderBinding, ToolCallRequest, ToolResultItem } from './types.js';
import { stringifyToolResult, validateToolArgs, type AnyToolDefinition } from './tool.js';

export interface AgentStep<TResponse> {
  turn: number;
  response: TResponse;
  toolCalls: ToolCallRequest[];
  toolResults: ToolResultItem[];
  /** How many of `toolCalls` reached their tool's `execute` this turn. */
  toolCallsDispatched: number;
  willStop: boolean;
}

export type BeforeToolCallOutcome = undefined | void | { block: string };

export interface RunAgentOptions<TResponse, TMessage> {
  binding: ProviderBinding<TResponse, TMessage>;
  callModel: (messages: TMessage[]) => Promise<TResponse>;
  tools: readonly AnyToolDefinition[];
  initialMessages: readonly TMessage[];
  /** Maximum model turns before stopping with reason 'max_turns'. Default 10. */
  maxTurns?: number;
  /** Tolerated error tool results per run; one more stops with 'max_tool_errors'. Default 5. */
  maxToolErrors?: number;
  /**
   * Maximum tool calls the whole run admits. Calls are admitted in the order
   * the model listed them, before any of them starts. An admitted call uses
   * its slot even if `beforeToolCall` blocks it, the tool is unknown, its
   * arguments are invalid or it throws. A call over the budget is not run at
   * all (no `beforeToolCall`, no validation, no `execute`) and gets a non-error
   * result telling the model so. The run keeps going, so the model can answer
   * without tools. Default: no limit.
   */
  maxToolCalls?: number;
  /**
   * Maximum tool calls in flight at once within one turn. Calls start in the
   * order the model listed them; `1` runs them one at a time. Results always
   * keep the model's order. Default: no limit (all calls of a turn start
   * together).
   */
  toolConcurrency?: number;
  /**
   * Cancels the run. Once aborted, no queued tool call starts: each call
   * checks the signal before `beforeToolCall`, after it, and again after
   * validation, right before `execute`. A call stopped this way gets a
   * non-error result saying it was not run, so the transcript stays valid.
   * Calls already running get the signal in their context and must cooperate
   * to stop; the run waits for them to settle.
   */
  signal?: AgentLoopAbortSignal;
  /** Transport-failure handler for callModel rejections (the loop's onError). Default: 'throw'. */
  retry?: (
    error: unknown,
    info: { attempt: number },
  ) => AgentLoopErrorAction | Promise<AgentLoopErrorAction>;
  onStep?: (step: AgentStep<TResponse>) => void | Promise<void>;
  beforeToolCall?: (call: {
    toolName: string;
    toolCallId: string;
    args: unknown;
  }) => BeforeToolCallOutcome | Promise<BeforeToolCallOutcome>;
}

export type RunAgentReason = 'done' | 'max_turns' | 'max_tool_errors' | 'aborted' | 'error';

export interface RunAgentResult<TResponse, TMessage> {
  /** Complete transcript, final assistant answer included. */
  messages: TMessage[];
  lastResponse: TResponse | undefined;
  /**
   * How `lastResponse` finished. Present whenever `lastResponse` is. With
   * `reason: 'done'` it tells a normal answer (`'success'`) apart from a
   * truncated (`'incomplete'`), refused or filtered (`'refused'`), or
   * unrecognized (`'unknown'`) finish. Comes from `binding.classifyOutcome`
   * when the binding has it; otherwise it is derived (see {@link outcomeOf}).
   */
  outcome?: ModelOutcome;
  reason: RunAgentReason;
  turns: number;
  /**
   * Tool calls the model requested in turns that ran tools, including calls
   * that were blocked, failed, or not run because of `maxToolCalls` or
   * cancellation.
   */
  toolCallsMade: number;
  /** Tool calls whose tool `execute` was actually invoked. */
  toolCallsDispatched: number;
  durationMs: number;
}

interface RunContext<TMessage> {
  messages: TMessage[];
  turn: number;
  toolErrors: number;
  toolCallsMade: number;
  toolCallsAdmitted: number;
  toolCallsDispatched: number;
  capExceeded: boolean;
}

/** One finished call, and whether it reached its tool's `execute`. */
interface SettledCall {
  item: ToolResultItem;
  dispatched: boolean;
}

/**
 * Sentinel thrown by our own llmCaller wrapper to stop the loop after the
 * tool-error cap is exceeded, without spending another model call. Routed to
 * 'stop' by our onError; never escapes runAgent.
 */
class MaxToolErrorsStop extends Error {
  constructor() {
    // Stryker disable next-line StringLiteral: the sentinel never escapes runAgent, so its message is unobservable.
    super('maxToolErrors exceeded');
  }
}

/**
 * Map `items` through `fn` with at most `limit` calls in flight. Calls start
 * in index order and results keep it. If a call rejects, no further call
 * starts; the calls already running settle first, then the first rejection
 * is rethrown.
 */
async function mapWithConcurrency<T, R>(
  items: readonly T[],
  limit: number,
  fn: (item: T) => Promise<R>,
): Promise<R[]> {
  // Stryker disable next-line ArrayDeclaration: every slot is assigned before it is read.
  const results: R[] = [];
  let next = 0;
  const failures: unknown[] = [];
  const worker = async (): Promise<void> => {
    while (failures.length === 0 && next < items.length) {
      const index = next;
      next += 1;
      try {
        results[index] = await fn(items[index]);
      } catch (error) {
        failures.push(error);
      }
    }
  };
  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, worker));
  if (failures.length > 0) {
    throw failures[0];
  }
  return results;
}

/** A binding may return one message or several; history always gets a flat list. */
function asArray<T>(value: T | T[]): T[] {
  return Array.isArray(value) ? value : [value];
}

function assertLimit(name: string, value: number, min: number): void {
  if (value !== Infinity && !(Number.isInteger(value) && value >= min)) {
    throw new Error(`runAgent: ${name} must be an integer >= ${min} or Infinity`);
  }
}

/**
 * Classify how a response finished. Uses `binding.classifyOutcome` when
 * present. Otherwise derives it: `'success'` when `isDone`, `'tool_calls'`
 * when tool calls were extracted, and `'unknown'` for anything else, with no
 * `finishReason`.
 */
export function outcomeOf<TResponse, TMessage>(
  binding: ProviderBinding<TResponse, TMessage>,
  response: TResponse,
): ModelOutcome {
  if (binding.classifyOutcome !== undefined) {
    return binding.classifyOutcome(response);
  }
  if (binding.isDone(response)) {
    return { status: 'success', finishReason: undefined };
  }
  if (binding.extractToolCalls(response).length > 0) {
    return { status: 'tool_calls', finishReason: undefined };
  }
  return { status: 'unknown', finishReason: undefined };
}

/**
 * A turn is terminal when the binding says it is done, when it requested no
 * tools, or when the binding classifies it as anything other than a normal
 * tool-call finish. Terminal turns never run tools.
 */
function isTerminal<TResponse, TMessage>(
  binding: ProviderBinding<TResponse, TMessage>,
  response: TResponse,
): boolean {
  return (
    binding.isDone(response) ||
    binding.extractToolCalls(response).length === 0 ||
    (binding.classifyOutcome !== undefined &&
      binding.classifyOutcome(response).status !== 'tool_calls')
  );
}

export async function runAgent<TResponse, TMessage>(
  options: RunAgentOptions<TResponse, TMessage>,
): Promise<RunAgentResult<TResponse, TMessage>> {
  const {
    binding,
    callModel,
    tools,
    initialMessages,
    maxTurns = 10,
    maxToolErrors = 5,
    maxToolCalls = Infinity,
    toolConcurrency = Infinity,
    signal,
    retry,
    onStep,
    beforeToolCall,
  } = options;

  const toolsByName = new Map(tools.map((t) => [t.name, t]));
  if (toolsByName.size !== tools.length) {
    throw new Error('runAgent: duplicate tool name in tools array');
  }
  assertLimit('maxToolCalls', maxToolCalls, 0);
  assertLimit('toolConcurrency', toolConcurrency, 1);

  // A function, not an inline check, so TypeScript doesn't narrow `aborted`
  // across the awaits between checks.
  const isAborted = (): boolean => signal?.aborted === true;

  const executeToolCall = async (call: ToolCallRequest): Promise<SettledCall> => {
    const base = { toolCallId: call.toolCallId, toolName: call.toolName };
    const notRun = (why: string): SettledCall => ({
      item: { ...base, result: `Tool "${call.toolName}" was not run: ${why}.`, isError: false },
      dispatched: false,
    });
    const cancelled = (): SettledCall => notRun('the run was cancelled');
    const done = (result: string, isError: boolean, dispatched = false): SettledCall => ({
      item: { ...base, result, isError },
      dispatched,
    });

    if (isAborted()) {
      return cancelled();
    }

    if (beforeToolCall) {
      const outcome = await beforeToolCall({
        toolName: call.toolName,
        toolCallId: call.toolCallId,
        args: call.rawArgs,
      });
      if (outcome !== undefined && 'block' in outcome) {
        // Intentional block: surfaced to the model as a normal (non-error) result.
        return done(outcome.block, false);
      }
      if (isAborted()) {
        return cancelled();
      }
    }

    const def = toolsByName.get(call.toolName);
    if (def === undefined) {
      const available = [...toolsByName.keys()].join(', ');
      return done(`Unknown tool "${call.toolName}". Available tools: ${available}`, true);
    }

    const validated = await validateToolArgs(def.schema, call.rawArgs);
    if (!validated.ok) {
      return done(validated.message, true);
    }
    if (isAborted()) {
      return cancelled();
    }

    try {
      const value = await def.execute(validated.value, {
        toolCallId: call.toolCallId,
        ...(signal !== undefined ? { signal } : {}),
      });
      return done(stringifyToolResult(value), false, true);
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      return done(`Tool "${call.toolName}" failed: ${message}`, true, true);
    }
  };

  const overBudget = (call: ToolCallRequest): Promise<SettledCall> =>
    Promise.resolve({
      item: {
        toolCallId: call.toolCallId,
        toolName: call.toolName,
        result: `Tool "${call.toolName}" was not run: this run's budget of ${String(maxToolCalls)} tool calls is used up.`,
        isError: false,
      },
      dispatched: false,
    });

  const loopResult = await agentLoop<TResponse, RunContext<TMessage>>({
    initialContext: {
      messages: [...initialMessages],
      turn: 0,
      toolErrors: 0,
      toolCallsMade: 0,
      toolCallsAdmitted: 0,
      toolCallsDispatched: 0,
      capExceeded: false,
    },
    maxLoops: maxTurns,
    signal,
    llmCaller: (ctx) => {
      if (ctx.capExceeded) {
        throw new MaxToolErrorsStop();
      }
      return callModel(ctx.messages);
    },
    stopCondition: (response) => isTerminal(binding, response),
    onError: (error, info) => {
      if (error instanceof MaxToolErrorsStop) {
        return 'stop';
      }
      return retry ? retry(error, { attempt: info.attempt }) : 'throw';
    },
    updateContext: async (response, ctx) => {
      const turn = ctx.turn + 1;
      const toolCalls = binding.extractToolCalls(response);
      // Admit calls in model order before any of them starts, so the budget
      // never depends on how fast earlier calls run.
      const admitted = Math.max(
        0,
        Math.min(toolCalls.length, maxToolCalls - ctx.toolCallsAdmitted),
      );
      const settled = await mapWithConcurrency(
        toolCalls.map((call, index) => ({ call, index })),
        toolConcurrency,
        ({ call, index }) => (index < admitted ? executeToolCall(call) : overBudget(call)),
      );
      const toolResults = settled.map((s) => s.item);
      const toolCallsDispatched = settled.filter((s) => s.dispatched).length;
      const toolErrors = ctx.toolErrors + toolResults.filter((r) => r.isError).length;
      const capExceeded = toolErrors > maxToolErrors;

      const messages = [
        ...ctx.messages,
        ...asArray(binding.toAssistantMessage(response)),
        ...asArray(binding.toToolResultMessage(toolResults)),
      ];

      if (onStep) {
        await onStep({
          turn,
          response,
          toolCalls,
          toolResults,
          toolCallsDispatched,
          willStop: capExceeded || turn >= maxTurns || isAborted(),
        });
      }

      return {
        messages,
        turn,
        toolErrors,
        toolCallsMade: ctx.toolCallsMade + toolCalls.length,
        toolCallsAdmitted: ctx.toolCallsAdmitted + admitted,
        toolCallsDispatched: ctx.toolCallsDispatched + toolCallsDispatched,
        capExceeded,
      };
    },
  });

  const ctx = loopResult.finalContext;
  let messages = ctx.messages;
  let reason: RunAgentReason;
  let turns = loopResult.iterations;

  switch (loopResult.reason) {
    case 'stop_condition': {
      reason = 'done';
      // The loop does not run updateContext for the terminal response; fold it
      // here so result.messages is always the complete transcript.
      const response = loopResult.lastResponse as TResponse;
      messages = [...ctx.messages, ...asArray(binding.toAssistantMessage(response))];
      if (onStep) {
        await onStep({
          turn: loopResult.iterations,
          response,
          // Reported for observability only — terminal turns never run
          // tools, so any calls extracted here (e.g. from an abnormal finish
          // that happens to carry a tool-call shape) are unexecuted.
          toolCalls: binding.extractToolCalls(response),
          toolResults: [],
          toolCallsDispatched: 0,
          willStop: true,
        });
      }
      break;
    }
    case 'max_loops': {
      reason = 'max_turns';
      break;
    }
    case 'aborted': {
      reason = 'aborted';
      break;
    }
    case 'error': {
      // The iteration that stopped produced no response: don't count it as a turn.
      turns = loopResult.iterations - 1;
      reason = ctx.capExceeded ? 'max_tool_errors' : 'error';
      break;
    }
  }

  return {
    messages,
    lastResponse: loopResult.lastResponse,
    ...(loopResult.lastResponse !== undefined
      ? { outcome: outcomeOf(binding, loopResult.lastResponse) }
      : {}),
    reason,
    turns,
    toolCallsMade: ctx.toolCallsMade,
    toolCallsDispatched: ctx.toolCallsDispatched,
    durationMs: loopResult.durationMs,
  };
}
