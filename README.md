# llm-agent-harness

**Keep your provider SDK. Keep your messages. Keep your architecture. Add a correct tool loop.**

## Why

Agent frameworks work great right up until an LLM provider ships something the
framework hasn't caught up with yet — a new request field, a new message
format, a built-in tool, a reasoning control, a caching feature. When that
happens you're stuck waiting for a framework release, working around the
abstraction, or forking it.

The problem isn't framework _size_. It's framework _ownership of the provider
interaction_. This harness avoids that structurally: your application keeps
calling the provider SDK directly — you write `callModel`, you own the
request, you see your SDK's own message and response types. The harness owns
exactly one thing: the generic tool-loop mechanics (parse tool calls, validate
arguments, execute tools, fold results back into history, decide when to
stop). New provider capabilities land in your `callModel` the moment the
provider ships them — no harness release required.

| The application owns               | The harness owns                        |
| ---------------------------------- | --------------------------------------- |
| provider SDK, model invocation     | tool dispatch                           |
| request options                    | argument validation                     |
| retries, authentication, transport | concurrent execution                    |
| provider-specific capabilities     | model-visible error feedback            |
|                                    | transcript updates, stopping conditions |

`llm-agent-harness` builds on [`llm-agent-loop`](https://github.com/rjolaverria/llm-agent-loop),
which stops even lower: `llmCaller`, `stopCondition`, `updateContext`,
`onError`, abort. This package adds exactly the layer every agent framework
provides on top of a loop like that — and where they tend to bury it under
telemetry, middleware, registries, and UI integration.

## Install

```bash
npm install llm-agent-harness
```

You also need your provider's SDK and a [Standard Schema](https://standardschema.dev/)
validator (Zod ≥3.24, Valibot ≥1.0, ArkType ≥2.0, ...) — for example:

```bash
npm install @anthropic-ai/sdk zod
```

Provider SDKs (`@anthropic-ai/sdk`, `openai`, `@google/genai`) are **type-only
optional peer dependencies** of `llm-agent-harness` — they're only required if
you import the corresponding subpath (`llm-agent-harness/anthropic`, etc.), and
even then only for their types. The harness never imports a provider SDK at
runtime.

## Quick start

```ts
import Anthropic from '@anthropic-ai/sdk';
import { z } from 'zod';
import { runAgent, tool } from 'llm-agent-harness';
import { anthropicBinding, toAnthropicTools } from 'llm-agent-harness/anthropic';

const client = new Anthropic();

const weatherSchema = z.object({ location: z.string() });
const weather = tool({
  name: 'get_weather',
  description: 'Get the current weather for a location.',
  schema: weatherSchema,
  jsonSchema: z.toJSONSchema(weatherSchema),
  execute: ({ location }) => `The weather in ${location} is sunny and 72°F.`,
});

const result = await runAgent({
  binding: anthropicBinding,
  callModel: (messages) =>
    client.messages.create({
      model: 'claude-sonnet-4-6',
      max_tokens: 1024,
      tools: toAnthropicTools([weather]),
      messages,
    }),
  tools: [weather],
  initialMessages: [{ role: 'user', content: 'What is the weather in San Francisco?' }],
});

console.log(result.reason, result.messages);
```

`client` is a plain `Anthropic` instance — nothing wraps it. `callModel` is a
function you wrote, calling `client.messages.create` exactly as you would
without this library, with whatever request options you want. `messages` and
`result.messages` are `Anthropic.MessageParam[]` — your SDK's own type, not a
normalized one. The only things `llm-agent-harness` adds are `runAgent`,
`tool()`, and the `anthropicBinding`/`toAnthropicTools` pair that tells the
loop how Anthropic's wire format works.

(This scenario is exercised live in
[`examples/anthropic.ts`](./examples/anthropic.ts) — the same weather-tool
call, wrapped in a runnable `main()` — and every file under `examples/` is
typechecked via `npm run typecheck:examples`
(`tsc -p tsconfig.examples.json --noEmit`), wired into CI. See
[`examples/README.md`](./examples/README.md) to run it yourself.)

## Build a binding from scratch

Shipped bindings are the fastest way to get started, but the documented API
surface of this library — the thing you're actually meant to learn — is the
`ProviderBinding` interface. It's four small, pure functions answering the
four questions that differ per provider:

```ts
interface ProviderBinding<TResponse, TMessage> {
  /** Tool calls requested in this response. */
  extractToolCalls(response: TResponse): ToolCallRequest[];

  /** Model finished with a plain answer — no more tool calls this turn. */
  isDone(response: TResponse): boolean;

  /** Fold this response into history as the assistant turn. */
  toAssistantMessage(response: TResponse): TMessage;

  /** Format executed-tool results for the next request. */
  toToolResultMessage(results: ToolResultItem[]): TMessage | TMessage[];

  /** Optional: how this response finished (success, incomplete, refused, ...). */
  classifyOutcome?(response: TResponse): ModelOutcome;
}
```

`ToolCallRequest` is `{ toolCallId, toolName, rawArgs: unknown }`. `rawArgs`
is provider-parsed — a binding decodes JSON-string arguments (OpenAI does
this) before handing them to you. `ToolResultItem` is
`{ toolCallId, toolName, result: string, isError: boolean }`.
`classifyOutcome` is for reporting only and never changes which tools run;
see [Model outcomes](#model-outcomes) below. Leave it out and `outcomeOf`
reports `'unknown'`.

Some providers keep history as one entry per output item, so a response
doesn't fold into a single assistant message. For those, implement
`MultiMessageProviderBinding` instead: the same interface with
`toAssistantMessages(response): TMessage[]` in place of
`toAssistantMessage`. `runAgent` appends those messages in order. It is a
separate hook rather than a wider return type, so an existing binding, and
any code that calls its `toAssistantMessage`, is untouched, and a provider
whose single message is itself an array is never mistaken for a list.
`runAgent` and `outcomeOf` accept either kind (`AnyProviderBinding`).

Here is the entire shipped Anthropic binding, `src/anthropic.ts`, unabridged —
about 70 lines once you strip comments:

```ts
import type Anthropic from '@anthropic-ai/sdk';
import type { ModelOutcome, ProviderBinding, ToolResultItem } from './types.js';
import type { AnyToolDefinition } from './tool.js';

export const anthropicBinding: ProviderBinding<Anthropic.Message, Anthropic.MessageParam> = {
  extractToolCalls(response) {
    if (response.stop_reason !== 'tool_use') {
      return [];
    }
    return response.content
      .filter((block): block is Anthropic.ToolUseBlock => block.type === 'tool_use')
      .map((block) => ({ toolCallId: block.id, toolName: block.name, rawArgs: block.input }));
  },

  isDone(response) {
    return response.stop_reason === 'end_turn';
  },

  toAssistantMessage(response) {
    const content =
      response.stop_reason === 'tool_use'
        ? response.content
        : response.content.filter((block) => block.type !== 'tool_use');
    const safeContent =
      content.length > 0 ? content : [{ type: 'text' as const, text: '[response truncated]' }];
    return { role: 'assistant', content: safeContent };
  },

  classifyOutcome(response): ModelOutcome {
    const finishReason = response.stop_reason ?? undefined;
    switch (response.stop_reason) {
      case 'end_turn':
      case 'stop_sequence':
        return { status: 'success', finishReason };
      case 'tool_use':
        return { status: 'tool_calls', finishReason };
      case 'max_tokens':
      case 'model_context_window_exceeded':
      case 'pause_turn':
        return { status: 'incomplete', finishReason };
      case 'refusal':
        return { status: 'refused', finishReason };
      default:
        return { status: 'unknown', finishReason };
    }
  },

  toToolResultMessage(results: ToolResultItem[]) {
    return {
      role: 'user',
      content: results.map((r) => ({
        type: 'tool_result' as const,
        tool_use_id: r.toolCallId,
        content: r.result,
        ...(r.isError ? { is_error: true } : {}),
      })),
    };
  },
};

/** Map harness tool definitions to Anthropic's wire format for your own messages.create call. */
export function toAnthropicTools(tools: readonly AnyToolDefinition[]): Anthropic.Tool[] {
  return tools.map((t) => ({
    name: t.name,
    description: t.description,
    input_schema: t.jsonSchema as Anthropic.Tool.InputSchema,
  }));
}
```

Walking through it:

- **`extractToolCalls`** — gated on `stop_reason === 'tool_use'` first: any
  other stop reason returns `[]` even if a `tool_use` block happens to be
  present, because an abnormal finish (`max_tokens`, `refusal`, ...) can carry
  an incomplete or unsafe tool call that shouldn't be executed. Only once that
  guard passes does it filter `response.content` for `type === 'tool_use'` and
  map each block's `id`/`name`/`input` onto the harness's neutral
  `ToolCallRequest` shape. No parsing needed — Anthropic's `input` is already a
  structured object.
- **`isDone`** — Anthropic sets `stop_reason: 'end_turn'` when the model is
  finished talking. Any other stop reason (`tool_use`, `max_tokens`,
  `stop_sequence`) means "not done" as far as the harness is concerned; the
  loop's own logic (see below) additionally treats "no tool calls extracted"
  as terminal, which — combined with the `extractToolCalls` gate above —
  covers `max_tokens` truncation and other abnormal finishes gracefully
  instead of spinning forever or running an unsafe call.
- **`toAssistantMessage`** — fold the raw response into history exactly as
  Anthropic's own multi-turn API expects it: `{ role: 'assistant', content:
response.content }`. On a normal `tool_use` turn every block (text and
  tool_use) is included verbatim, matching what was actually executed; on
  any other stop reason, `tool_use` blocks are filtered out before folding —
  echoing a tool call that was never executed would leave it unanswered and
  Anthropic rejects that on the next request — while text/other blocks are
  kept. If that filtering leaves nothing (an abnormal turn whose content was
  only `tool_use` blocks), a minimal placeholder text block is folded
  instead of empty content, since Anthropic rejects empty content — and
  empty/whitespace-only text blocks — on replay.
- **`classifyOutcome`** — maps `stop_reason` onto the harness's five outcome
  statuses so a caller can tell a real answer from a truncated or refused
  one without reading provider fields. `stop_sequence` counts as success
  (you asked for it); `pause_turn` counts as incomplete (send the response
  back to let the model continue); any value the SDK adds later falls
  through to `'unknown'`. The raw `stop_reason` rides along as
  `finishReason`.
- **`toToolResultMessage`** — Anthropic wants tool results back as a single
  `user` message containing one `tool_result` content block per call, each
  tagged with the `tool_use_id` it answers and an optional `is_error` flag.
  Returning one message (not an array) is fine — the harness accepts either.

`toAnthropicTools` isn't part of `ProviderBinding` at all; it's a plain helper
mapping `{ name, description, jsonSchema }` to Anthropic's `Tool[]` wire
format, for you to pass to your own `client.messages.create({ tools: ... })`
call. Every shipped binding exports one.

### The shipped bindings, side by side

The four `ProviderBinding` functions exist because these three things differ
per provider API. Once you've read one binding, the others are the same shape
with different plumbing:

|                               | Where tool calls live                                                    | How "done" is signaled                                                                                                             | How results go back                                                                                       |
| ----------------------------- | ------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| **Anthropic**                 | `tool_use` blocks in `response.content`                                  | `stop_reason === 'end_turn'`                                                                                                       | one `user` message with `tool_result` content blocks (one per call, keyed by `tool_use_id`)               |
| **OpenAI** (Chat Completions) | `message.tool_calls`, arguments as a JSON _string_                       | `finish_reason === 'stop'`                                                                                                         | one `role: 'tool'` message per call, keyed by `tool_call_id`                                              |
| **OpenAI** (Responses)        | `function_call` items in `response.output`, arguments as a JSON _string_ | `status === 'completed'` with no `function_call` items                                                                             | one `function_call_output` item per call, keyed by `call_id`                                              |
| **Gemini**                    | `functionCall` parts in the candidate's `content.parts`                  | _absence_ of `functionCall` parts (Gemini reports `finishReason: STOP` even on tool-call turns, so that field alone is unreliable) | one `user` message with `functionResponse` parts, each wrapping the result as `{ result }` or `{ error }` |

Every shipped binding's `extractToolCalls` is gated on its provider's own
"this is a well-formed tool-call turn" signal (`stop_reason === 'tool_use'`
for Anthropic, `finish_reason === 'tool_calls'` for OpenAI, `finishReason ===
'STOP'` for Gemini) and returns `[]` for anything else, even if a tool-call
shape happens to be present in the response. An abnormal finish therefore
never executes a tool — it becomes a terminal turn (`reason: 'done'`) for the
caller to inspect via `lastResponse`.

Two provider quirks worth calling out because they're easy to miss when
writing your own binding:

- **OpenAI's arguments arrive as a string.** `openaiBinding.extractToolCalls`
  runs `JSON.parse` on `call.function.arguments` before handing `rawArgs` to
  the harness; a parse failure is passed through as the raw string so
  schema validation rejects it visibly instead of the binding swallowing it.
  Relatedly, `toAssistantMessage` folds only `type: 'function'` tool_calls
  into history — the same ones `extractToolCalls`/execution act on — so a
  mixed function-and-custom-tool response never echoes a custom tool_call_id
  that would go unanswered on the next request.
- **The Responses API has no single assistant message.** A response is a
  list of output items (reasoning, messages, function calls), so
  `openaiResponsesBinding` is a `MultiMessageProviderBinding`, and its
  `toAssistantMessages` returns every output item, natively and in order, which the harness appends to the transcript
  one by one. Results go back by `call_id` (not the item's own `id`). On any
  finish other than a completed tool-call turn, `function_call` items are
  dropped from the replay, and custom-tool calls are always dropped, so no
  call is left without a `function_call_output`.
- **Gemini's tool-call `id` is optional.** When Gemini omits
  `functionCall.id`, `geminiBinding` synthesizes a `name-index` id per call
  and echoes it back in the matching `functionResponse.id`. This is accepted
  by the typed API (`id` is an optional field) but has not yet been verified
  against live Gemini responses — treat it as a reasonable guess, not a
  documented contract.

### Shipped bindings are sugar — the interface is the product

None of this is special. `anthropicBinding`, `openaiBinding`,
`openaiResponsesBinding` and `geminiBinding` are reference implementations, not a walled garden. If your
provider isn't one of the three, or you'd rather not add a type-only peer
dependency, or you disagree with a detail of how one of them formats
messages: **copy the ~100 lines and own them.** The `ProviderBinding`
interface — four pure functions, no client, no HTTP, no types of its own — is
the actual documented surface of this library. The shipped bindings' source
doubles as their own documentation; reading this section _is_ reading the
binding.

## API reference

### `runAgent(options)`

```ts
const result = await runAgent({
  binding, // ProviderBinding<TResponse, TMessage>
  callModel, // (messages: TMessage[]) => Promise<TResponse>
  tools, // ToolDefinition[]
  initialMessages, // TMessage[]
  maxTurns, // number, default 10
  maxToolErrors, // number, default 5
  maxToolRequests, // number, default no limit
  toolConcurrency, // number, default no limit
  signal, // AbortSignal, optional
  retry, // (error, { attempt }) => 'retry' | 'stop' | 'throw', optional
  onStep, // per-turn observability callback, optional
  beforeToolCall, // tool-call guard hook, optional
});
```

| Option            | Type                                                   | Default         | Notes                                                                                                                                                                                                                                                                  |
| ----------------- | ------------------------------------------------------ | --------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `binding`         | `ProviderBinding<TResponse, TMessage>`                 | —               | Required. Also single-sources the types of `callModel` and `result.messages` — pass `anthropicBinding` and both are typed as Anthropic's own types, no casts.                                                                                                          |
| `callModel`       | `(messages: TMessage[]) => Promise<TResponse>`         | —               | Required. Your provider call, in full — request options, model choice, and retries/auth/transport are entirely yours.                                                                                                                                                  |
| `tools`           | `ToolDefinition[]`                                     | —               | Required. Duplicate tool names reject immediately (a harness-level programming error, never swallowed).                                                                                                                                                                |
| `initialMessages` | `TMessage[]`                                           | —               | Required. The starting transcript, in your provider's own message format.                                                                                                                                                                                              |
| `maxTurns`        | `number`                                               | `10`            | Maximum model turns before the run stops with `reason: 'max_turns'`.                                                                                                                                                                                                   |
| `maxToolErrors`   | `number`                                               | `5`             | Tolerated error tool results across the whole run; one more than this stops the run with `reason: 'max_tool_errors'`. See below for what counts.                                                                                                                       |
| `maxToolRequests` | `number`                                               | no limit        | Tool requests the whole run admits, whether or not they run. See [Tool budgets and concurrency](#tool-budgets-and-concurrency).                                                                                                                                        |
| `toolConcurrency` | `number`                                               | no limit        | Tool calls in flight at once within a turn; `1` runs them one at a time in the model's order. See [Tool budgets and concurrency](#tool-budgets-and-concurrency).                                                                                                       |
| `signal`          | `AbortSignal`                                          | —               | Forwarded to the underlying loop. If aborted, the run resolves with `reason: 'aborted'` (never throws). It does **not** interrupt an in-flight `callModel` — forward it into your own request (e.g. `fetch`'s `signal`) if you want the network call itself cancelled. |
| `retry`           | `(error, { attempt }) => 'retry' \| 'stop' \| 'throw'` | rejects the run | Handles `callModel` rejections (transport failures) only — this is `llm-agent-loop`'s `onError` under the hood. Return `'retry'` to call the model again, `'stop'` to end the run with `reason: 'error'`, or `'throw'` to re-raise.                                    |
| `onStep`          | `(step) => void \| Promise<void>`                      | —               | Per-turn observability; see below.                                                                                                                                                                                                                                     |
| `beforeToolCall`  | `(call) => void \| { block: string } \| Promise<...>`  | —               | The one guard hook, called before every tool execution; see below.                                                                                                                                                                                                     |

#### Result

```ts
{
  messages: TMessage[];          // complete transcript, final answer included
  lastResponse: TResponse | undefined;
  reason: 'done' | 'max_turns' | 'max_tool_errors' | 'aborted' | 'error';
  turns: number;
  toolCallsMade: number;         // tool calls the model requested
  toolCallsDispatched: number;   // tool calls whose execute actually ran
  durationMs: number;
}
```

`messages` is always the complete transcript, including the final assistant
answer — the harness folds the terminal turn in itself, so you never have to
special-case "the last response isn't in the array yet."

`reason` values:

- `'done'` — the model produced a plain answer (`binding.isDone` was true, or
  no tool calls were extracted at all — which also covers abnormal finishes
  like `max_tokens` truncation or a refused/filtered response that happened to
  carry a tool-call shape; shipped bindings only extract tool calls from a
  well-formed tool-call turn, so any other finish reason ends the run here
  too; inspect `lastResponse` to tell these cases apart).
- `'max_turns'` — `maxTurns` was reached before the model finished.
- `'max_tool_errors'` — more than `maxToolErrors` tool calls came back as
  errors across the run.
- `'aborted'` — `signal` fired.
- `'error'` — `retry` returned `'stop'` for a `callModel` rejection. This is
  the only path that produces `'error'`.

To find out how `lastResponse` finished, see the next section.

#### Model outcomes

`reason: 'done'` only says the run stopped because the model stopped asking
for tools. To find out _why_ the model stopped, and tell a real answer from
one that was cut off or refused, pass `lastResponse` to the opt-in
`outcomeOf` helper:

```ts
import { outcomeOf, runAgent } from 'llm-agent-harness';

const result = await runAgent({ binding: anthropicBinding, callModel, tools, initialMessages });

if (result.lastResponse !== undefined) {
  const outcome = outcomeOf(anthropicBinding, result.lastResponse);
  if (outcome.status !== 'success') {
    // Truncated, refused/filtered, or something unrecognized. Decide here
    // whether to show the partial answer, retry, or continue. The provider's
    // own value is in outcome.finishReason.
  }
}
```

`outcomeOf` returns `{ status, finishReason }`. `finishReason` is the
provider's raw value, verbatim. `status` is one of:

| `status`       | Meaning                                                                                   |
| -------------- | ----------------------------------------------------------------------------------------- |
| `'success'`    | The model finished normally with a plain answer.                                          |
| `'tool_calls'` | The model finished normally by requesting tools (seen with `max_turns` or an early stop). |
| `'incomplete'` | The model stopped before finishing: output-token or context-window limit, paused turn.    |
| `'refused'`    | The model refused, or the provider filtered or blocked the response.                      |
| `'unknown'`    | Anything else, including finish values the binding doesn't recognize yet.                 |

How the shipped bindings map provider values:

|                | Anthropic `stop_reason`                                     | OpenAI `finish_reason`                                 | Gemini `finishReason`                                                                                                                                                                             |
| -------------- | ----------------------------------------------------------- | ------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `'success'`    | `end_turn`, `stop_sequence`                                 | `stop`                                                 | `STOP` with no `functionCall` parts                                                                                                                                                               |
| `'tool_calls'` | `tool_use`                                                  | `tool_calls`                                           | `STOP` with `functionCall` parts                                                                                                                                                                  |
| `'incomplete'` | `max_tokens`, `model_context_window_exceeded`, `pause_turn` | `length`                                               | `MAX_TOKENS`                                                                                                                                                                                      |
| `'refused'`    | `refusal`                                                   | `content_filter`, or any finish with `message.refusal` | `SAFETY`, `RECITATION`, `BLOCKLIST`, `PROHIBITED_CONTENT`, `SPII`, `IMAGE_SAFETY`, `IMAGE_PROHIBITED_CONTENT`, `IMAGE_RECITATION`; a blocked prompt (`promptFeedback.blockReason`, no candidates) |
| `'unknown'`    | anything else                                               | anything else (e.g. `function_call`), or no choice     | anything else (e.g. `MALFORMED_FUNCTION_CALL`, `OTHER`)                                                                                                                                           |

The Responses binding reads `status` and `incomplete_details.reason`
instead: `completed` is `'success'`, or `'tool_calls'` when the output has
`function_call` items, or `'refused'` when an output message has a `refusal`
part; `incomplete` with `max_output_tokens` (or no reason) is `'incomplete'`;
`incomplete` with `content_filter` is `'refused'`; anything else (`failed`,
`cancelled`, `in_progress`, `queued`) is `'unknown'`. `finishReason` is the
incomplete reason when there is one, otherwise `status`.

**Reporting only.** `runAgent` never calls `classifyOutcome`, and its result
and control flow are the same with or without it. `extractToolCalls` is the
one place that decides which calls are eligible to run, so a binding that
must not run the calls on a truncated or refused response returns none from
`extractToolCalls`, and drops them in `toAssistantMessage` so the transcript
stays valid for the next request. The shipped bindings do both.

For a binding without `classifyOutcome`, `outcomeOf` returns
`{ status: 'unknown', finishReason: undefined }` for every response; it
doesn't guess from `isDone` or `extractToolCalls`. `outcomeOf` works on any
response, so you can also call it inside `onStep`.

### `tool(def)`

```ts
function tool<TSchema extends StandardSchemaV1>(def: {
  name: string;
  description: string;
  schema: TSchema; // any Standard Schema validator
  jsonSchema: Record<string, unknown>; // what goes on the wire to the provider
  execute: (
    args: StandardSchemaV1.InferOutput<TSchema>, // fully typed, no casts
    ctx: { toolCallId: string; signal?: AbortSignal },
  ) => unknown | Promise<unknown>;
}): ToolDefinition<TSchema>;
```

- `schema` is any [Standard Schema](https://standardschema.dev/) validator —
  Zod ≥3.24, Valibot ≥1.0, ArkType ≥2.0 all comply natively, with no adapter
  needed. `execute`'s `args` parameter is inferred from it directly.
- `jsonSchema` is **explicit and required**, separate from `schema`. Standard
  Schema is a validation contract, not a schema-description format — it
  carries no JSON Schema, and generating one from an arbitrary validator would
  mean depending on a specific one. For Zod v4 this is a one-liner:
  `jsonSchema: z.toJSONSchema(schema)`. This keeps the harness at zero runtime
  dependencies except `llm-agent-loop` (plus the types-only
  `@standard-schema/spec`, which ships as a regular `dependencies` entry so
  consumers' TypeScript can resolve the `StandardSchemaV1` types our own
  `dist/*.d.ts` reference, but contributes no runtime code), at the cost of
  one explicit field.
- `execute`'s return value: a `string` passes through untouched; `undefined`
  becomes `''`; anything else is `JSON.stringify`'d. Thrown errors never
  escape — see the error-handling table below.
- `ctx` is deliberately minimal: `{ toolCallId, signal }`, where `signal` is
  the run's own `AbortSignal` (if you passed one to `runAgent`) so a
  long-running tool can cancel cooperatively. Anything else a tool needs, it
  closes over.

### `onStep`

```ts
onStep?: (step: {
  turn: number;
  response: TResponse;
  toolCalls: ToolCallRequest[];
  toolResults: ToolResultItem[];
  toolCallsDispatched: number; // how many of toolCalls reached execute
  willStop: boolean;
}) => void | Promise<void>;
```

Called once per turn, after tool execution for that turn has completed (on
the final, tool-call-free turn, `toolCalls` and `toolResults` are both empty
and `willStop` is `true`). Use it for logging, tracing, or token accounting.
If it returns a promise, the run awaits it before continuing.

### `beforeToolCall`

```ts
beforeToolCall?: (call: { toolName: string; toolCallId: string; args: unknown }) =>
  | void                 // proceed
  | { block: string }    // skip execution; the string becomes the tool result
                          //   the model sees (isError: false — does not count
                          //   toward maxToolErrors, blocks are intentional)
  | Promise<void | { block: string }>;
```

This is the one hook the harness needs, because tool execution is the only
black box it introduces — everything else (model calls, history, settings)
you already control via `callModel`. It's the primitive for human-in-the-loop
approval, policy allowlists, dry-run modes, and audit-with-veto. An approval
gate looks like this:

```ts
const result = await runAgent({
  // ...
  beforeToolCall: async ({ toolName, args }) => {
    if (toolName !== 'delete_file') return; // no approval needed

    const approved = await askUserToApprove(`Delete ${(args as { path: string }).path}?`);
    if (!approved) {
      return { block: 'User denied the request.' };
    }
    // fall through — implicit `return;` proceeds with execution
  },
});
```

Deliberately out of scope for this hook: mutating arguments (the validation
feedback path — an error result the model can self-correct from — is the
mechanism for wrong args, not silent rewriting) and an `afterToolCall`
counterpart (that's what `onStep` is for).

### Tool budgets and concurrency

By default every tool call the model requests in a turn starts at once, with
no cap on the run. Two options bound that before anything is dispatched:

- **`maxToolRequests`** caps the tool requests the whole run admits. It is
  an admissions budget, not a count of tools that ran: at the start of each
  tool turn the harness admits requests in the order the model listed them,
  up to what is left of the budget, before any of them starts. So the same
  response always admits the same requests, however fast each tool is. An
  admitted request uses its slot even if `beforeToolCall` blocks it, the tool
  is unknown, its arguments are invalid or it throws; `toolCallsDispatched`
  counts only the ones whose `execute` started. A request over the budget is
  not run at all (no `beforeToolCall`, no validation, no `execute`) and gets
  the result `Tool "<name>" was not run: this run's budget of N tool requests
is used up.`, with `isError: false`, so every call in the transcript still
  has a result. The harness doesn't retry or recover: the run carries on, the
  model sees that result on its next turn, and anything else is your call
  (for example from `onStep`).
- **`toolConcurrency`** caps how many calls of one turn are in flight at once.
  Calls start in the model's order, and each one holds its slot through
  `beforeToolCall`, validation and `execute`. `1` runs them one after another.
  The results always come back in the model's order. If a `beforeToolCall`
  hook or a validator throws, the default (no limit) rejects the run at once,
  as before, without waiting for the turn's other calls. With a limit, no
  further call starts, the calls already running settle, and then the run
  rejects with the first error.

**Cancellation.** Once `signal` aborts, no queued call starts. Each call
checks the signal before `beforeToolCall`, after it, and again after
validation, right before `execute`. A call stopped this way gets the result
`Tool "<name>" was not run: the run was cancelled.`, with `isError: false`, so
every tool call in the transcript still has a matching result. Calls that are
already running are not interrupted: they get the signal in `ctx.signal` and
should stop early themselves. The run waits for them, folds the turn into
`messages`, and resolves with `reason: 'aborted'`.

**Requested vs dispatched.** `result.toolCallsMade` counts the calls the model
requested in turns that ran tools, including blocked, failed and not-run
ones. `result.toolCallsDispatched` (and `step.toolCallsDispatched` per turn)
counts only the calls whose `execute` was actually invoked.

```ts
const result = await runAgent({
  // ...
  maxToolRequests: 20, // at most 20 tool requests admitted in the whole run
  toolConcurrency: 4, // at most 4 at once
  signal: AbortSignal.timeout(60_000),
});
```

### Error handling

None of the tool-call failure modes below throw out of `runAgent` — they all
become a model-visible tool result so the model can see what happened (and,
for validation and unknown-tool errors, usually self-correct):

| Failure                                                             | Behavior                                                                                                                                |
| ------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| `callModel` rejects (transport)                                     | Routed to `retry` (the loop's `onError`); default is to reject the run.                                                                 |
| Model sends invalid tool arguments                                  | Error tool result with the Standard Schema issues, formatted readably; **counts toward `maxToolErrors`**.                               |
| Model calls an unknown tool name                                    | Error tool result naming the available tools; **counts toward `maxToolErrors`**.                                                        |
| Tool `execute` throws                                               | Error tool result with the thrown error's message; **counts toward `maxToolErrors`**.                                                   |
| `beforeToolCall` returns `{ block }`                                | Non-error tool result (the block string); **does not count** toward `maxToolErrors` — blocks are intentional, not failures.             |
| `signal` aborts                                                     | The run resolves with `reason: 'aborted'` (never throws); forward the signal into `callModel` yourself to cut off an in-flight request. |
| A call over `maxToolRequests`, or still queued when `signal` aborts | Non-error tool result saying the tool was not run; **does not count** toward `maxToolErrors`.                                           |
| Binding or harness programming error (e.g. duplicate tool names)    | Rejects immediately. Never swallowed.                                                                                                   |

`maxToolErrors` (default `5`) exists to stop infinite error ping-pong between
the model and the harness: it's a per-run cap across the three counted cases
above, combined. Exceed it and the run stops immediately with
`reason: 'max_tool_errors'` instead of burning another model call.

## Shipped bindings

Each provider binding lives behind its own subpath, so importing one doesn't
pull the other providers' types into your build:

```ts
import { anthropicBinding, toAnthropicTools } from 'llm-agent-harness/anthropic';
import { openaiBinding, toOpenAITools } from 'llm-agent-harness/openai';
import { openaiResponsesBinding, toOpenAIResponsesTools } from 'llm-agent-harness/openai-responses';
import { geminiBinding, toGeminiTools } from 'llm-agent-harness/gemini';
```

| Subpath                              | Binding                                  | Tools helper                    | Peer dependency                             |
| ------------------------------------ | ---------------------------------------- | ------------------------------- | ------------------------------------------- |
| `llm-agent-harness/anthropic`        | `anthropicBinding`                       | `toAnthropicTools(tools)`       | `@anthropic-ai/sdk`                         |
| `llm-agent-harness/openai`           | `openaiBinding` (Chat Completions)       | `toOpenAITools(tools)`          | `openai`                                    |
| `llm-agent-harness/openai-responses` | `openaiResponsesBinding` (Responses API) | `toOpenAIResponsesTools(tools)` | `openai` (a version with the Responses API) |
| `llm-agent-harness/gemini`           | `geminiBinding`                          | `toGeminiTools(tools)`          | `@google/genai`                             |

The corresponding provider SDK is a **type-only, optional** peer dependency:
`llm-agent-harness` never imports it at runtime (`import type` only), so
these subpaths add zero runtime weight beyond the types. You need the SDK
installed as a real dependency in your own app regardless, since you're the
one calling `client.messages.create` / `client.chat.completions.create` /
`client.responses.create` / `client.models.generateContent`.

Each `toXTools(tools)` helper maps your `tool()` definitions' `{ name,
description, jsonSchema }` to that provider's wire format for the `tools`
field of your own request — nothing more. `toOpenAIResponsesTools` sets
`strict: false`, because strict mode only accepts schemas in OpenAI's strict
subset; turn it on yourself if your schemas qualify.

### OpenAI: Chat Completions or Responses

Both OpenAI bindings stay supported; pick the one that matches the API you
call. `openaiResponsesBinding` keeps the transcript as native Responses input
items, so reasoning items, messages and function calls go back to the API
as they came out, with no flattening into Chat Completions messages. The one
exception is a call the harness won't run (a custom-tool call, or a function
call on a turn that stops); it is dropped, along with any reasoning item
right before it, since the API rejects a reasoning item without its follower:

```ts
import { openaiResponsesBinding, toOpenAIResponsesTools } from 'llm-agent-harness/openai-responses';

const result = await runAgent({
  binding: openaiResponsesBinding,
  callModel: (input) =>
    client.responses.create({
      model: 'gpt-5-mini',
      tools: toOpenAIResponsesTools(tools),
      input,
      store: false,
      include: ['reasoning.encrypted_content'],
    }),
  tools,
  initialMessages: [{ role: 'user', content: 'What is the weather in San Francisco?' }],
});
```

The binding replays reasoning items between turns. With `store: false`, the
API can't look them up by id, so ask for `reasoning.encrypted_content` as
above, or leave `store` on. `callModel` sends the full transcript as `input`
each turn rather than chaining with `previous_response_id`; that request is
yours, so you can change it.

## Recipe: structured output

There is no `outputSchema` option, and there won't be one — you already have
everything you need. Because `result.messages` is the complete transcript in
your provider's own types, and `result.lastResponse` is your SDK's own
response object, validating a typed final answer (and retrying when the
model gets it wrong) is ordinary application code:

```ts
import { z } from 'zod';
import { runAgent } from 'llm-agent-harness';

const Report = z.object({ city: z.string(), tempF: z.number() });

async function runStructured<T extends z.ZodType>(
  schema: T,
  options: Parameters<typeof runAgent<Anthropic.Message, Anthropic.MessageParam>>[0],
  maxAttempts = 3,
): Promise<z.infer<T>> {
  let messages = options.initialMessages;

  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    const result = await runAgent({ ...options, initialMessages: messages });
    const text = result.lastResponse?.content.find((b) => b.type === 'text')?.text ?? '';
    const parsed = schema.safeParse(JSON.parse(text || '{}'));

    if (parsed.success) {
      return parsed.data;
    }

    // Hand the failure back to the model and let it correct itself, exactly
    // like the harness does for invalid tool arguments.
    const issues = parsed.error.issues.map((i) => `${i.path.join('.')}: ${i.message}`).join('; ');
    messages = [
      ...result.messages,
      { role: 'user', content: `Invalid output: ${issues}. Reply with valid JSON only.` },
    ];
  }

  throw new Error(`No valid structured output after ${maxAttempts} attempts`);
}
```

Two details make this work rather than fight you:

- **Ask the provider for JSON in your own `callModel`.** Set
  `response_format: { type: 'json_schema', … }` (OpenAI),
  `config.responseSchema` (Gemini), or a schema-shaped tool (Anthropic) —
  request construction is yours, so every provider's native structured-output
  mode is available to you at full fidelity, including options this library
  has never heard of.
- **Extracting the text needs no abstraction.** `lastResponse` is
  `Anthropic.Message` / `OpenAI.ChatCompletion` / `GenerateContentResponse` —
  you read your own provider's shape directly, so there is nothing for a
  binding to normalize.

If you'd rather have the model _call_ a final-answer tool than emit JSON
text, that's a plain `tool()` — no special support required:

```ts
let answer: z.infer<typeof Report> | undefined;

const submitReport = tool({
  name: 'submit_report',
  description: 'Submit the final report. Call this when you have the answer.',
  schema: Report,
  jsonSchema: z.toJSONSchema(Report),
  execute: (report) => {
    answer = report; // validated by the harness before execute runs
    return 'Report submitted.';
  },
});
```

Invalid arguments come back to the model as an error tool result and it
retries on its own — the self-correction loop described under
[Error handling](#error-handling), for free.

## Relationship to `llm-agent-loop`

`llm-agent-harness` is built on top of
[`llm-agent-loop`](https://github.com/rjolaverria/llm-agent-loop), unmodified
— `runAgent` drives `agentLoop` underneath, mapping `callModel` to
`llmCaller`, `maxTurns` to `maxLoops`, and folding tool dispatch into
`updateContext`/`stopCondition`. `llm-agent-loop` is the actual dependency
(zero dependencies of its own); this package adds only the tool-loop layer
described above.

If you don't need tool calling at all — or want to hand-roll your own
tool-dispatch logic instead of using this harness's — depend on
`llm-agent-loop` directly. It's the smaller, more general primitive, and
everything here is built from public pieces of it.

## Non-goals

This library intentionally does not do the following. The full design
rationale lives in the project's design notes.

- **Provider abstraction / normalized messages.** Refusing this is the point
  of the design — you always see your provider's own types.
- **Telemetry, middleware, registries, UI helpers, RAG, handoffs, MCP,
  evals.** Out of scope; compose them yourself around `callModel` and
  `onStep`.
- **Dependency-injection context for tools.** Tools close over what they
  need instead.
- **A tool-approval subsystem.** `beforeToolCall` is the primitive; build
  policy on top of it.
- **A structured-output feature.** Not a gap — because you own the request
  and see your provider's own types, a typed-and-validated final answer with
  model-visible retry is a dozen lines of your own code. See
  [Recipe: structured output](#recipe-structured-output).
- **Streaming text deltas.** Per-turn observability via `onStep` exists from
  day one; token-level streaming would need each binding to grow a streaming
  half, so it stays out until there's a concrete reason.
