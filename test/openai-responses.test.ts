import { describe, expect, expectTypeOf, it } from 'vitest';
import type OpenAI from 'openai';
import { z } from 'zod';
import { openaiResponsesBinding, toOpenAIResponsesTools } from '../src/openai-responses.js';
import { runAgent } from '../src/run.js';
import { tool } from '../src/tool.js';

type Response = OpenAI.Responses.Response;
type InputItem = OpenAI.Responses.ResponseInputItem;

/** A Responses API response with just the fields the binding reads, as recorded from the API. */
function response(
  output: Record<string, unknown>[],
  status = 'completed',
  incompleteReason?: string,
): Response {
  return {
    id: 'resp_1',
    object: 'response',
    created_at: 1,
    model: 'gpt-5',
    status,
    incomplete_details: incompleteReason === undefined ? null : { reason: incompleteReason },
    output,
  } as unknown as Response;
}

const reasoning = { id: 'rs_1', type: 'reasoning', summary: [] };
const functionCall = (id: string, name: string, args: string) => ({
  id: `fc_${id}`,
  type: 'function_call',
  call_id: `call_${id}`,
  name,
  arguments: args,
  status: 'completed',
});
const message = (text: string) => ({
  id: 'msg_1',
  type: 'message',
  role: 'assistant',
  status: 'completed',
  content: [{ type: 'output_text', text, annotations: [] }],
});
const refusalMessage = {
  id: 'msg_2',
  type: 'message',
  role: 'assistant',
  status: 'completed',
  content: [{ type: 'refusal', refusal: "I can't help with that." }],
};
const customCall = {
  id: 'ctc_1',
  type: 'custom_tool_call',
  call_id: 'call_custom',
  name: 'grammar',
  input: 'x',
};

const parallelCalls = response([
  reasoning,
  functionCall('1', 'get_weather', '{"location":"SF"}'),
  functionCall('2', 'get_weather', '{"location":"NYC"}'),
]);
const finalAnswer = response([message('Sunny in SF, rainy in NYC.')]);

describe('openaiResponsesBinding', () => {
  it('extracts every function_call item in order, keyed by call_id, with parsed arguments', () => {
    expect(openaiResponsesBinding.extractToolCalls(parallelCalls)).toEqual([
      { toolCallId: 'call_1', toolName: 'get_weather', rawArgs: { location: 'SF' } },
      { toolCallId: 'call_2', toolName: 'get_weather', rawArgs: { location: 'NYC' } },
    ]);
  });

  it('passes unparseable argument strings through for validation to reject', () => {
    const [call] = openaiResponsesBinding.extractToolCalls(
      response([functionCall('1', 'get_weather', '{oops')]),
    );
    expect(call!.rawArgs).toBe('{oops');
  });

  it('extracts nothing from an incomplete or refused response, even with function calls', () => {
    const calls = [functionCall('1', 'get_weather', '{"location":"SF"}')];
    expect(
      openaiResponsesBinding.extractToolCalls(response(calls, 'incomplete', 'max_output_tokens')),
    ).toEqual([]);
    expect(openaiResponsesBinding.extractToolCalls(response([refusalMessage, ...calls]))).toEqual(
      [],
    );
  });

  it('is done only on a completed plain answer', () => {
    expect(openaiResponsesBinding.isDone(finalAnswer)).toBe(true);
    expect(openaiResponsesBinding.isDone(parallelCalls)).toBe(false);
    expect(openaiResponsesBinding.isDone(response([message('cut')], 'incomplete'))).toBe(false);
  });

  it('replays every output item natively and in order on a tool-call turn', () => {
    expect(openaiResponsesBinding.toAssistantMessages(parallelCalls)).toEqual([
      reasoning,
      functionCall('1', 'get_weather', '{"location":"SF"}'),
      functionCall('2', 'get_weather', '{"location":"NYC"}'),
    ]);
  });

  it('drops function calls that will not run, so no call_id is left unanswered', () => {
    const cut = response(
      [reasoning, message('partial'), functionCall('1', 'get_weather', '{"loc')],
      'incomplete',
      'max_output_tokens',
    );
    expect(openaiResponsesBinding.toAssistantMessages(cut)).toEqual([
      reasoning,
      message('partial'),
    ]);
  });

  it('drops a reasoning item whose following item is dropped, including a run of them', () => {
    const rs2 = { ...reasoning, id: 'rs_2' };
    const rs3 = { ...reasoning, id: 'rs_3' };
    const mixed = response([
      reasoning,
      customCall,
      rs2,
      rs3,
      functionCall('1', 'get_weather', '{}'),
    ]);
    expect(openaiResponsesBinding.toAssistantMessages(mixed)).toEqual([
      rs2,
      rs3,
      functionCall('1', 'get_weather', '{}'),
    ]);
    const cut = response([reasoning, rs2, functionCall('1', 'x', '{')], 'incomplete');
    expect(openaiResponsesBinding.toAssistantMessages(cut)).toEqual([]);
  });

  it('drops a reasoning item that ends the output', () => {
    const trailing = response([message('partial'), reasoning], 'incomplete');
    expect(openaiResponsesBinding.toAssistantMessages(trailing)).toEqual([message('partial')]);
  });

  it('drops custom-tool calls, which the harness never runs', () => {
    const mixed = response([customCall, functionCall('1', 'get_weather', '{}')]);
    expect(openaiResponsesBinding.toAssistantMessages(mixed)).toEqual([
      functionCall('1', 'get_weather', '{}'),
    ]);
    expect(openaiResponsesBinding.extractToolCalls(mixed)).toEqual([
      { toolCallId: 'call_1', toolName: 'get_weather', rawArgs: {} },
    ]);
  });

  it('returns one function_call_output per result, matched by call_id', () => {
    expect(
      openaiResponsesBinding.toToolResultMessage([
        { toolCallId: 'call_1', toolName: 'get_weather', result: 'sunny', isError: false },
        { toolCallId: 'call_2', toolName: 'get_weather', result: 'Tool failed: x', isError: true },
      ]),
    ).toEqual([
      { type: 'function_call_output', call_id: 'call_1', output: 'sunny' },
      { type: 'function_call_output', call_id: 'call_2', output: 'Tool failed: x' },
    ]);
  });

  it('maps tools to non-strict Responses function tools', () => {
    const t = tool({
      name: 'get_weather',
      description: 'Get weather',
      schema: z.object({ location: z.string() }),
      jsonSchema: { type: 'object', properties: { location: { type: 'string' } } },
      execute: () => 'x',
    });
    expect(toOpenAIResponsesTools([t])).toEqual([
      {
        type: 'function',
        name: 'get_weather',
        description: 'Get weather',
        parameters: { type: 'object', properties: { location: { type: 'string' } } },
        strict: false,
      },
    ]);
  });
});

describe('openaiResponsesBinding finish gates', () => {
  const call = functionCall('1', 'x', '{}');
  it.each([
    ['a plain answer', finalAnswer, true, 0],
    ['function calls', parallelCalls, false, 2],
    ['a refusal part', response([refusalMessage]), false, 0],
    ['a refusal next to function calls', response([refusalMessage, call]), false, 0],
    [
      'an output-token cutoff with a call',
      response([message('cut'), call], 'incomplete', 'max_output_tokens'),
      false,
      0,
    ],
    ['a content-filter cutoff', response([call], 'incomplete', 'content_filter'), false, 0],
    ['an incomplete response with no reason', response([call], 'incomplete'), false, 0],
    ['a failed response with a call', response([call], 'failed'), false, 0],
    ['a failed response with text', response([message('x')], 'failed'), false, 0],
    ['a background response still in progress', response([call], 'in_progress'), false, 0],
    [
      'a response with no status',
      { ...response([message('x')]), status: undefined } as Response,
      false,
      0,
    ],
  ])('for %s, isDone is %s and %i calls are extracted', (_label, r, done, calls) => {
    expect(openaiResponsesBinding.isDone(r)).toBe(done);
    expect(openaiResponsesBinding.extractToolCalls(r)).toHaveLength(calls);
  });

  it('treats a refusal part as a refusal even when the message also has text', () => {
    const mixed = response([
      { ...refusalMessage, content: [message('Sure.').content[0], refusalMessage.content[0]] },
      call,
    ]);
    expect(openaiResponsesBinding.isDone(mixed)).toBe(false);
    expect(openaiResponsesBinding.extractToolCalls(mixed)).toEqual([]);
  });
});

describe('openaiResponsesBinding with runAgent', () => {
  const weather = tool({
    name: 'get_weather',
    description: 'Get weather',
    schema: z.object({ location: z.string() }),
    jsonSchema: { type: 'object', properties: { location: { type: 'string' } } },
    execute: ({ location }) => (location === 'SF' ? 'sunny' : 'rainy'),
  });

  it('runs parallel calls and sends native items back in order', async () => {
    const script = [parallelCalls, finalAnswer];
    const seen: InputItem[][] = [];
    let i = 0;
    const result = await runAgent({
      binding: openaiResponsesBinding,
      callModel: (messages) => {
        expectTypeOf(messages).toEqualTypeOf<InputItem[]>();
        seen.push([...messages]);
        return Promise.resolve(script[i++]!);
      },
      tools: [weather],
      initialMessages: [{ role: 'user', content: 'Weather in SF and NYC?' }],
    });
    expect(result.reason).toBe('done');
    expect(result.lastResponse).toBe(finalAnswer);
    expect(seen[1]).toEqual([
      { role: 'user', content: 'Weather in SF and NYC?' },
      reasoning,
      functionCall('1', 'get_weather', '{"location":"SF"}'),
      functionCall('2', 'get_weather', '{"location":"NYC"}'),
      { type: 'function_call_output', call_id: 'call_1', output: 'sunny' },
      { type: 'function_call_output', call_id: 'call_2', output: 'rainy' },
    ]);
    expect(result.messages).toEqual([...seen[1]!, message('Sunny in SF, rainy in NYC.')]);
    expectTypeOf(result.lastResponse).toEqualTypeOf<Response | undefined>();
  });

  it('stops on an incomplete response without running its calls', async () => {
    let ran = 0;
    const counted = tool({ ...weather, execute: () => String(++ran) });
    const cut = response(
      [reasoning, functionCall('1', 'get_weather', '{"loc')],
      'incomplete',
      'max_output_tokens',
    );
    const result = await runAgent({
      binding: openaiResponsesBinding,
      callModel: () => Promise.resolve(cut),
      tools: [counted],
      initialMessages: [{ role: 'user', content: 'hi' }],
    });
    expect(ran).toBe(0);
    expect(result.reason).toBe('done');
    // The reasoning item went with its cut-off call, so the history can be resumed.
    expect(result.messages).toEqual([{ role: 'user', content: 'hi' }]);
  });

  it('resumes from an incomplete turn with no reasoning item left without its follower', async () => {
    const cut = response(
      [reasoning, message('partial'), { ...reasoning, id: 'rs_2' }, functionCall('1', 'x', '{')],
      'incomplete',
      'max_output_tokens',
    );
    const first = await runAgent({
      binding: openaiResponsesBinding,
      callModel: () => Promise.resolve(cut),
      tools: [weather],
      initialMessages: [{ role: 'user', content: 'hi' }],
    });
    let resumedWith: InputItem[] = [];
    await runAgent({
      binding: openaiResponsesBinding,
      callModel: (messages) => {
        resumedWith = [...messages];
        return Promise.resolve(finalAnswer);
      },
      tools: [weather],
      initialMessages: [...first.messages, { role: 'user', content: 'go on' }],
    });
    expect(resumedWith).toEqual([
      { role: 'user', content: 'hi' },
      reasoning,
      message('partial'),
      { role: 'user', content: 'go on' },
    ]);
  });

  it('feeds invalid arguments back as a function_call_output the model can fix', async () => {
    const script = [response([functionCall('1', 'get_weather', '{"location":1}')]), finalAnswer];
    let i = 0;
    const seen: InputItem[][] = [];
    await runAgent({
      binding: openaiResponsesBinding,
      callModel: (messages) => {
        seen.push([...messages]);
        return Promise.resolve(script[i++]!);
      },
      tools: [weather],
      initialMessages: [{ role: 'user', content: 'hi' }],
    });
    const output = seen[1]!.at(-1) as OpenAI.Responses.ResponseInputItem.FunctionCallOutput;
    expect(output.call_id).toBe('call_1');
    expect(output.output).toContain('location');
  });
});
