// Reference binding for the openai package, Chat Completions API
// (type-only optional peer dependency). Copy it and own it if you prefer.
import type OpenAI from 'openai';
import type { ModelOutcome, ProviderBinding, ToolResultItem } from './types.js';
import type { AnyToolDefinition } from './tool.js';

/** JSON-parse tool arguments; on failure return the raw string so schema validation rejects it visibly. */
function parseArguments(raw: string): unknown {
  try {
    return JSON.parse(raw) as unknown;
  } catch {
    return raw;
  }
}

/**
 * openai@7's `ChatCompletionMessageToolCall` is a union of function-tool and
 * custom-tool calls (only function tools carry a JSON `arguments` string).
 * This harness only speaks the function-tool wire format, so custom-tool
 * calls are filtered out via this type guard.
 */
function isFunctionToolCall(
  call: OpenAI.ChatCompletionMessageToolCall,
): call is OpenAI.ChatCompletionMessageFunctionToolCall {
  return call.type === 'function';
}

/** How a Chat Completions response finished. */
function classifyOutcome(response: OpenAI.ChatCompletion): ModelOutcome {
  const choice = response.choices[0];
  if (choice === undefined) {
    return { status: 'unknown', finishReason: undefined };
  }
  const finishReason = choice.finish_reason;
  // A refusal arrives as finish_reason 'stop' with message.refusal set.
  if (choice.message.refusal) {
    return { status: 'refused', finishReason };
  }
  switch (finishReason) {
    case 'stop':
      return { status: 'success', finishReason };
    case 'tool_calls':
      return { status: 'tool_calls', finishReason };
    case 'length':
      return { status: 'incomplete', finishReason };
    case 'content_filter':
      return { status: 'refused', finishReason };
    default:
      return { status: 'unknown', finishReason };
  }
}

export const openaiBinding: ProviderBinding<
  OpenAI.ChatCompletion,
  OpenAI.ChatCompletionMessageParam
> = {
  extractToolCalls(response) {
    // Only a finish_reason of 'tool_calls' (without a refusal) guarantees a
    // well-formed, complete set of tool_calls. Other finishes (e.g. 'length',
    // 'content_filter', a refusal) can still carry tool_calls that are
    // incomplete or unsafe to run.
    if (classifyOutcome(response).status !== 'tool_calls') {
      return [];
    }
    // classifyOutcome only returns 'tool_calls' when the first choice exists.
    const toolCalls = response.choices[0].message.tool_calls?.filter(isFunctionToolCall) ?? [];
    return toolCalls.map((call) => ({
      toolCallId: call.id,
      toolName: call.function.name,
      rawArgs: parseArguments(call.function.arguments),
    }));
  },

  isDone(response) {
    return response.choices[0]?.finish_reason === 'stop';
  },

  toAssistantMessage(response) {
    const message = response.choices[0]?.message;
    // Only fold tool_calls on a normal tool-call finish — the same
    // gate extractToolCalls uses — and, within that, only function-type
    // calls, matching what executeToolCall actually runs. Any tool_calls
    // present on an abnormal finish (or a custom-tool call) were never
    // extracted/executed, so echoing them here would leave an unanswered
    // tool_call_id in the transcript and make the next API request invalid.
    const functionToolCalls =
      classifyOutcome(response).status === 'tool_calls'
        ? (message.tool_calls?.filter(isFunctionToolCall) ?? [])
        : [];
    const hasToolCalls = functionToolCalls.length > 0;
    const content = message?.content ?? null;
    // OpenAI requires content unless tool_calls is present. An abnormal
    // finish (length, content_filter, ...) whose only content was tool_calls
    // ends up here with content: null and no tool_calls (filtered out
    // above), which OpenAI rejects on replay — fall back to a minimal
    // placeholder string. Never reached when tool_calls survive the filter
    // above, or when content already carries real text.
    const safeContent = content === null && !hasToolCalls ? '[response truncated]' : content;
    return {
      role: 'assistant',
      content: safeContent,
      ...(hasToolCalls ? { tool_calls: functionToolCalls } : {}),
    };
  },

  classifyOutcome,

  toToolResultMessage(results: ToolResultItem[]) {
    // OpenAI has no is_error flag; the result text itself carries the error message.
    return results.map((r) => ({
      role: 'tool' as const,
      tool_call_id: r.toolCallId,
      content: r.result,
    }));
  },
};

/** Map harness tool definitions to OpenAI's wire format for your own chat.completions.create call. */
export function toOpenAITools(tools: readonly AnyToolDefinition[]): OpenAI.ChatCompletionTool[] {
  return tools.map((t) => ({
    type: 'function' as const,
    function: { name: t.name, description: t.description, parameters: t.jsonSchema },
  }));
}
