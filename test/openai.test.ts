import { describe, expect, expectTypeOf, it } from 'vitest';
import type OpenAI from 'openai';
import { z } from 'zod';
import { openaiBinding, toOpenAITools } from '../src/openai.js';
import { outcomeOf, runAgent } from '../src/run.js';
import { tool } from '../src/tool.js';

function completion(message: Record<string, unknown>, finishReason: string): OpenAI.ChatCompletion {
  return {
    id: 'chatcmpl-1',
    object: 'chat.completion',
    created: 1,
    model: 'gpt-4o',
    choices: [{ index: 0, message, finish_reason: finishReason, logprobs: null }],
  } as unknown as OpenAI.ChatCompletion;
}

const toolCallResponse = completion(
  {
    role: 'assistant',
    content: null,
    tool_calls: [
      {
        id: 'call_1',
        type: 'function',
        function: { name: 'get_weather', arguments: '{"location":"SF"}' },
      },
    ],
  },
  'tool_calls',
);

const finalResponse = completion({ role: 'assistant', content: 'Sunny.' }, 'stop');

const lengthWithToolCalls = completion(
  {
    role: 'assistant',
    content: null,
    tool_calls: [
      {
        id: 'call_1',
        type: 'function',
        function: { name: 'get_weather', arguments: '{"location":"SF"}' },
      },
    ],
  },
  'length',
);

const contentFilterWithToolCalls = completion(
  {
    role: 'assistant',
    content: null,
    tool_calls: [
      {
        id: 'call_1',
        type: 'function',
        function: { name: 'get_weather', arguments: '{"location":"SF"}' },
      },
    ],
  },
  'content_filter',
);

describe('openaiBinding', () => {
  it('extracts tool calls and JSON-parses the string arguments', () => {
    expect(openaiBinding.extractToolCalls(toolCallResponse)).toEqual([
      { toolCallId: 'call_1', toolName: 'get_weather', rawArgs: { location: 'SF' } },
    ]);
  });

  it('does not extract tool calls when finish_reason is length, even if tool_calls are present', () => {
    expect(openaiBinding.extractToolCalls(lengthWithToolCalls)).toEqual([]);
  });

  it('does not extract tool calls when finish_reason is content_filter, even if tool_calls are present', () => {
    expect(openaiBinding.extractToolCalls(contentFilterWithToolCalls)).toEqual([]);
  });

  it('passes unparseable argument strings through for validation to reject', () => {
    const bad = completion(
      {
        role: 'assistant',
        content: null,
        tool_calls: [
          { id: 'call_1', type: 'function', function: { name: 'get_weather', arguments: '{oops' } },
        ],
      },
      'tool_calls',
    );
    const [call] = openaiBinding.extractToolCalls(bad);
    expect(call!.rawArgs).toBe('{oops'); // schema validation will produce the model-visible error
  });

  it('is done on finish_reason stop, not tool_calls', () => {
    expect(openaiBinding.isDone(finalResponse)).toBe(true);
    expect(openaiBinding.isDone(toolCallResponse)).toBe(false);
  });

  it('handles empty choices as done-with-no-calls', () => {
    const empty = { ...finalResponse, choices: [] } as unknown as OpenAI.ChatCompletion;
    expect(openaiBinding.extractToolCalls(empty)).toEqual([]);
  });

  it('folds the assistant message preserving content and tool_calls', () => {
    const msg = openaiBinding.toAssistantMessage(toolCallResponse);
    expect(msg).toMatchObject({ role: 'assistant', content: null });
    expect((msg as { tool_calls: unknown[] }).tool_calls).toHaveLength(1);
  });

  it('folds only function tool_calls into the assistant message, dropping custom tool_calls', () => {
    const mixed = completion(
      {
        role: 'assistant',
        content: null,
        tool_calls: [
          {
            id: 'call_1',
            type: 'function',
            function: { name: 'get_weather', arguments: '{"location":"SF"}' },
          },
          { id: 'call_2', type: 'custom', custom: { name: 'shell', input: 'ls' } },
        ],
      },
      'tool_calls',
    );
    const msg = openaiBinding.toAssistantMessage(mixed) as { tool_calls?: unknown[] };
    expect(msg.tool_calls).toEqual([
      {
        id: 'call_1',
        type: 'function',
        function: { name: 'get_weather', arguments: '{"location":"SF"}' },
      },
    ]);
  });

  it('folds a placeholder content string when finish_reason is length and content is only tool_calls', () => {
    const msg = openaiBinding.toAssistantMessage(lengthWithToolCalls) as { tool_calls?: unknown[] };
    expect(msg).not.toHaveProperty('tool_calls');
    expect(msg).toEqual({ role: 'assistant', content: '[response truncated]' });
  });

  it('folds a placeholder content string when finish_reason is content_filter and content is only tool_calls', () => {
    const msg = openaiBinding.toAssistantMessage(contentFilterWithToolCalls) as {
      tool_calls?: unknown[];
    };
    expect(msg).not.toHaveProperty('tool_calls');
    expect(msg).toEqual({ role: 'assistant', content: '[response truncated]' });
  });

  it('omits tool_calls entirely when the only calls present are custom', () => {
    const customOnly = completion(
      {
        role: 'assistant',
        content: null,
        tool_calls: [{ id: 'call_2', type: 'custom', custom: { name: 'shell', input: 'ls' } }],
      },
      'tool_calls',
    );
    const msg = openaiBinding.toAssistantMessage(customOnly) as { tool_calls?: unknown[] };
    expect(msg).not.toHaveProperty('tool_calls');
  });

  it('formats tool results as one role:tool message per call', () => {
    const msgs = openaiBinding.toToolResultMessage([
      { toolCallId: 'call_1', toolName: 'get_weather', result: '72°F', isError: false },
      { toolCallId: 'call_2', toolName: 'x', result: 'failed', isError: true },
    ]);
    expect(msgs).toEqual([
      { role: 'tool', tool_call_id: 'call_1', content: '72°F' },
      { role: 'tool', tool_call_id: 'call_2', content: 'failed' },
    ]);
  });

  it('maps tool definitions to OpenAI wire format', () => {
    const t = tool({
      name: 'get_weather',
      description: 'Get weather',
      schema: z.object({ location: z.string() }),
      jsonSchema: { type: 'object', properties: { location: { type: 'string' } } },
      execute: () => '',
    });
    expect(toOpenAITools([t])).toEqual([
      {
        type: 'function',
        function: {
          name: 'get_weather',
          description: 'Get weather',
          parameters: { type: 'object', properties: { location: { type: 'string' } } },
        },
      },
    ]);
  });

  it('drives a full runAgent round-trip with scripted OpenAI responses', async () => {
    const script = [toolCallResponse, finalResponse];
    let i = 0;
    const weather = tool({
      name: 'get_weather',
      description: 'Get weather',
      schema: z.object({ location: z.string() }),
      jsonSchema: { type: 'object', properties: { location: { type: 'string' } } },
      execute: ({ location }) => `72°F in ${location}`,
    });
    const result = await runAgent({
      binding: openaiBinding,
      callModel: (messages) => {
        expectTypeOf(messages).toEqualTypeOf<OpenAI.ChatCompletionMessageParam[]>();
        return Promise.resolve(script[i++]!);
      },
      tools: [weather],
      initialMessages: [{ role: 'user', content: 'Weather in SF?' }],
    });
    expect(result.reason).toBe('done');
    // user, assistant(tool_calls), tool, assistant(final)
    expect(result.messages).toHaveLength(4);
  });
});

describe('openaiBinding.classifyOutcome', () => {
  const refusalResponse = completion(
    { role: 'assistant', content: null, refusal: "I can't help with that." },
    'stop',
  );
  const refusalWithToolCalls = completion(
    {
      role: 'assistant',
      content: null,
      refusal: "I can't help with that.",
      tool_calls: [
        {
          id: 'call_1',
          type: 'function',
          function: { name: 'get_weather', arguments: '{"location":"SF"}' },
        },
      ],
    },
    'tool_calls',
  );

  it.each([
    ['stop', 'success'],
    ['tool_calls', 'tool_calls'],
    ['length', 'incomplete'],
    ['content_filter', 'refused'],
    ['function_call', 'unknown'],
  ] as const)('classifies finish_reason %s as %s', (finishReason, status) => {
    expect(
      openaiBinding.classifyOutcome!(completion({ role: 'assistant', content: 'x' }, finishReason)),
    ).toEqual({ status, finishReason });
  });

  it('classifies a refusal message as refused even though finish_reason is stop', () => {
    expect(openaiBinding.classifyOutcome!(refusalResponse)).toEqual({
      status: 'refused',
      finishReason: 'stop',
    });
  });

  it('treats an empty refusal string as no refusal', () => {
    const response = completion({ role: 'assistant', content: 'Sunny.', refusal: '' }, 'stop');
    expect(openaiBinding.classifyOutcome!(response).status).toBe('success');
  });

  it('classifies empty choices as unknown with no finishReason', () => {
    const empty = { ...finalResponse, choices: [] } as OpenAI.ChatCompletion;
    expect(openaiBinding.classifyOutcome!(empty)).toEqual({
      status: 'unknown',
      finishReason: undefined,
    });
  });

  it('neither extracts nor folds tool_calls on a refusal that carries them', () => {
    expect(openaiBinding.extractToolCalls(refusalWithToolCalls)).toEqual([]);
    expect(openaiBinding.toAssistantMessage(refusalWithToolCalls)).toEqual({
      role: 'assistant',
      content: '[response truncated]',
    });
  });

  it.each([
    ['success', finalResponse, 'stop'],
    ['incomplete', lengthWithToolCalls, 'length'],
    ['refused', contentFilterWithToolCalls, 'content_filter'],
    ['refused', refusalWithToolCalls, 'tool_calls'],
  ] as const)(
    'runs no tools on a %s turn, and outcomeOf reports it from lastResponse',
    async (status, terminal, finishReason) => {
      let executed = 0;
      const weather = tool({
        name: 'get_weather',
        description: 'Get weather',
        schema: z.object({ location: z.string() }),
        jsonSchema: { type: 'object', properties: { location: { type: 'string' } } },
        execute: () => {
          executed++;
          return '72°F';
        },
      });
      const result = await runAgent({
        binding: openaiBinding,
        callModel: () => Promise.resolve(terminal),
        tools: [weather],
        initialMessages: [{ role: 'user', content: 'Weather in SF?' }],
      });
      expect(executed).toBe(0);
      expect(result.reason).toBe('done');
      expect(outcomeOf(openaiBinding, terminal)).toEqual({ status, finishReason });
      expect(result.lastResponse).toBe(terminal);
      expect(result.messages).toHaveLength(2);
    },
  );
});

describe('openaiBinding edge cases', () => {
  const empty = { ...finalResponse, choices: [] } as unknown as OpenAI.ChatCompletion;
  const toolCallsFinishWithoutCalls = completion(
    { role: 'assistant', content: null },
    'tool_calls',
  );

  it('extracts only function tool calls, dropping custom ones', () => {
    const mixed = completion(
      {
        role: 'assistant',
        content: null,
        tool_calls: [
          {
            id: 'call_1',
            type: 'function',
            function: { name: 'get_weather', arguments: '{"location":"SF"}' },
          },
          { id: 'call_2', type: 'custom', custom: { name: 'shell', input: 'ls' } },
        ],
      },
      'tool_calls',
    );
    expect(openaiBinding.extractToolCalls(mixed)).toEqual([
      { toolCallId: 'call_1', toolName: 'get_weather', rawArgs: { location: 'SF' } },
    ]);
  });

  it('extracts nothing from a tool_calls finish that carries no tool_calls', () => {
    expect(openaiBinding.extractToolCalls(toolCallsFinishWithoutCalls)).toEqual([]);
  });

  it('folds a placeholder for a tool_calls finish that carries no tool_calls', () => {
    expect(openaiBinding.toAssistantMessage(toolCallsFinishWithoutCalls)).toEqual({
      role: 'assistant',
      content: '[response truncated]',
    });
  });

  it('is not done when there are no choices', () => {
    expect(openaiBinding.isDone(empty)).toBe(false);
  });

  it('folds a placeholder when there are no choices', () => {
    expect(openaiBinding.toAssistantMessage(empty)).toEqual({
      role: 'assistant',
      content: '[response truncated]',
    });
  });

  it('folds a plain final answer with its text content', () => {
    expect(openaiBinding.toAssistantMessage(finalResponse)).toEqual({
      role: 'assistant',
      content: 'Sunny.',
    });
  });
});
