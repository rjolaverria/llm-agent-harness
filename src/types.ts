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
 * The parts every binding shares. Implementations must be pure:
 * `extractToolCalls` may be called more than once per response.
 */
export interface ProviderBindingBase<TResponse, TMessage> {
  extractToolCalls(response: TResponse): ToolCallRequest[];
  isDone(response: TResponse): boolean;
  toToolResultMessage(results: ToolResultItem[]): TMessage | TMessage[];
}

/**
 * The provider translation contract — the core of this library. Each
 * response folds into history as one assistant message.
 */
export interface ProviderBinding<TResponse, TMessage> extends ProviderBindingBase<
  TResponse,
  TMessage
> {
  toAssistantMessage(response: TResponse): TMessage;
}

/**
 * A binding whose provider keeps history as one entry per output item (the
 * OpenAI Responses API, for example), so a response folds into several
 * messages, appended in order.
 */
export interface MultiMessageProviderBinding<TResponse, TMessage> extends ProviderBindingBase<
  TResponse,
  TMessage
> {
  toAssistantMessages(response: TResponse): TMessage[];
}

/** Either kind of binding; what `runAgent` accepts. */
export type AnyProviderBinding<TResponse, TMessage> =
  ProviderBinding<TResponse, TMessage> | MultiMessageProviderBinding<TResponse, TMessage>;

/** Passed to every tool `execute`. Anything else a tool needs, it closes over. */
export interface ToolContext {
  toolCallId: string;
  signal?: AgentLoopAbortSignal;
}
