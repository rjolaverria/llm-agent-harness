// Reference binding for the openai package, Responses API (type-only optional
// peer dependency). Copy it and own it if you prefer. For Chat Completions,
// use ./openai.ts instead.
import type OpenAI from 'openai';
import type { ModelOutcome, MultiMessageProviderBinding, ToolResultItem } from './types.js';
import type { AnyToolDefinition } from './tool.js';

type Response = OpenAI.Responses.Response;
type OutputItem = OpenAI.Responses.ResponseOutputItem;
type InputItem = OpenAI.Responses.ResponseInputItem;
type FunctionCall = OpenAI.Responses.ResponseFunctionToolCall;

/** JSON-parse tool arguments; on failure return the raw string so schema validation rejects it visibly. */
function parseArguments(raw: string): unknown {
  try {
    return JSON.parse(raw) as unknown;
  } catch {
    return raw;
  }
}

function isFunctionCall(item: OutputItem): item is FunctionCall {
  return item.type === 'function_call';
}

/** Whether any output message carries a refusal content part. */
function hasRefusal(response: Response): boolean {
  return response.output.some(
    (item) => item.type === 'message' && item.content.some((part) => part.type === 'refusal'),
  );
}

/** How a Responses API response finished. */
function classifyOutcome(response: Response): ModelOutcome {
  const status = response.status;
  if (status === 'incomplete') {
    const reason = response.incomplete_details?.reason;
    return {
      status: reason === 'content_filter' ? 'refused' : 'incomplete',
      finishReason: reason ?? status,
    };
  }
  if (status !== 'completed') {
    return { status: 'unknown', finishReason: status };
  }
  if (hasRefusal(response)) {
    return { status: 'refused', finishReason: status };
  }
  if (response.output.some(isFunctionCall)) {
    return { status: 'tool_calls', finishReason: status };
  }
  return { status: 'success', finishReason: status };
}

export const openaiResponsesBinding: MultiMessageProviderBinding<Response, InputItem> = {
  extractToolCalls(response) {
    // Only a completed response guarantees complete function_call items; an
    // incomplete or refused one can carry calls that are cut off or unsafe.
    if (classifyOutcome(response).status !== 'tool_calls') {
      return [];
    }
    // Results go back by call_id, not by the item's own id.
    return response.output.filter(isFunctionCall).map((call) => ({
      toolCallId: call.call_id,
      toolName: call.name,
      rawArgs: parseArguments(call.arguments),
    }));
  },

  isDone(response) {
    return classifyOutcome(response).status === 'success';
  },

  toAssistantMessages(response) {
    // Replay the output items as input items, in order: reasoning, messages
    // and function calls stay native, so the next request sees exactly what
    // the model produced. Function calls are kept only on a tool-call finish,
    // the same gate extractToolCalls uses, because the API rejects a
    // function_call with no matching function_call_output. Custom-tool calls
    // are never run by the harness, so they are dropped for the same reason.
    const runsTools = classifyOutcome(response).status === 'tool_calls';
    const output = response.output;
    const keep = output.map(
      (item) => item.type !== 'custom_tool_call' && (runsTools || !isFunctionCall(item)),
    );
    // The API also rejects a reasoning item without the item that followed
    // it, so a reasoning item goes only if the next item stays. Walking
    // backwards settles a run of reasoning items in one pass.
    for (let i = output.length - 1; i >= 0; i--) {
      if (output[i].type === 'reasoning') {
        keep[i] = keep[i + 1] === true;
      }
    }
    // Output items are accepted back as input; a few output item types only
    // declare a wider `status` union than their input counterparts.
    return output.filter((_item, i) => keep[i]) as InputItem[];
  },

  classifyOutcome,

  toToolResultMessage(results: ToolResultItem[]) {
    // The Responses API has no error flag; the output text carries the error message.
    return results.map((r) => ({
      type: 'function_call_output' as const,
      call_id: r.toolCallId,
      output: r.result,
    }));
  },
};

/** Map harness tool definitions to Responses API function tools for your own responses.create call. */
export function toOpenAIResponsesTools(
  tools: readonly AnyToolDefinition[],
): OpenAI.Responses.FunctionTool[] {
  return tools.map((t) => ({
    type: 'function' as const,
    name: t.name,
    description: t.description,
    parameters: t.jsonSchema,
    // Strict mode needs every schema to follow OpenAI's strict subset, which
    // an arbitrary jsonSchema may not. Opt in yourself if yours does.
    strict: false,
  }));
}
