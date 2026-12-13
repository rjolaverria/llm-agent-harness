import type { AgentLoopAbortSignal } from 'llm-agent-loop';

/** A tool invocation the model requested, normalized only in *envelope* (never message shape). */
export interface ToolCallRequest {
  toolCallId: string;
  toolName: string;
  /** Provider-parsed arguments; bindings decode JSON-string args before handing them over. */
  rawArgs: unknown;
}

/** Outcome of one tool call, fed back to the model via the binding. */
export interface ToolResultItem {
  toolCallId: string;
  toolName: string;
  result: string;
  isError: boolean;
}

/**
 * How a model response finished, in provider-neutral terms.
 *
 * - `'success'` — the model finished normally with a plain answer.
 * - `'tool_calls'` — the model finished normally by requesting tools.
 * - `'incomplete'` — the model stopped before finishing (e.g. an output-token
 *   limit, a context-window limit, or a paused turn the caller must resume).
 * - `'refused'` — the model refused, or the provider filtered or blocked the
 *   response.
 * - `'unknown'` — any other finish, including values a binding doesn't
 *   recognize yet.
 */
export type ModelOutcomeStatus = 'success' | 'tool_calls' | 'incomplete' | 'refused' | 'unknown';

/** A response's {@link ModelOutcomeStatus} plus the provider's own finish value, verbatim. */
export interface ModelOutcome {
  status: ModelOutcomeStatus;
  /**
   * The provider's raw finish value (Anthropic `stop_reason`, OpenAI
   * `finish_reason`, Gemini `finishReason` or block reason), or `undefined`
   * when the response carries none.
   */
  finishReason: string | undefined;
}

/**
 * The provider translation contract — the core of this library. Implementations
 * must be pure: `extractToolCalls` may be called more than once per response.
 */
export interface ProviderBinding<TResponse, TMessage> {
  extractToolCalls(response: TResponse): ToolCallRequest[];
  isDone(response: TResponse): boolean;
  /**
   * Fold the response into history as the assistant turn. Return an array
   * when the provider's history holds one entry per output item (the OpenAI
   * Responses API, for example); entries are appended in order.
   */
  toAssistantMessage(response: TResponse): TMessage | TMessage[];
  toToolResultMessage(results: ToolResultItem[]): TMessage | TMessage[];
  /**
   * Optional, for reporting only. Classify how a response finished; read it
   * through `outcomeOf(binding, response)`. `runAgent` never calls it, so it
   * has no effect on which tools run: `extractToolCalls` alone decides that,
   * and should return no calls for a response whose calls must not run.
   */
  classifyOutcome?(response: TResponse): ModelOutcome;
}

/** Passed to every tool `execute`. Anything else a tool needs, it closes over. */
export interface ToolContext {
  toolCallId: string;
  signal?: AgentLoopAbortSignal;
}
