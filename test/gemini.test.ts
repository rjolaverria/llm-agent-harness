import { describe, expect, expectTypeOf, it } from 'vitest';
import type { Content, GenerateContentResponse } from '@google/genai';
import { z } from 'zod';
import { geminiBinding, toGeminiTools } from '../src/gemini.js';
import { outcomeOf, runAgent } from '../src/run.js';
import { tool } from '../src/tool.js';

function response(parts: unknown[], finishReason = 'STOP'): GenerateContentResponse {
  return {
    candidates: [{ content: { role: 'model', parts }, finishReason, index: 0 }],
  } as unknown as GenerateContentResponse;
}

const toolCallResponse = response([
  { functionCall: { id: 'fc_1', name: 'get_weather', args: { location: 'SF' } } },
]);
const finalResponse = response([{ text: 'Sunny.' }]);

const maxTokensWithFunctionCall = response(
  [{ functionCall: { id: 'fc_1', name: 'get_weather', args: { location: 'SF' } } }],
  'MAX_TOKENS',
);

const malformedFunctionCall = response(
  [{ functionCall: { id: 'fc_1', name: 'get_weather', args: { location: 'SF' } } }],
  'MALFORMED_FUNCTION_CALL',
);

const maxTokensWithTextAndFunctionCall = response(
  [
    { text: 'Let me check.' },
    { functionCall: { id: 'fc_1', name: 'get_weather', args: { location: 'SF' } } },
  ],
  'MAX_TOKENS',
);

const stopWithEmptyParts = response([], 'STOP');

describe('geminiBinding', () => {
  it('extracts functionCall parts', () => {
    expect(geminiBinding.extractToolCalls(toolCallResponse)).toEqual([
      { toolCallId: 'fc_1', toolName: 'get_weather', rawArgs: { location: 'SF' } },
    ]);
  });

  it('does not extract tool calls when finishReason is MAX_TOKENS, even if a functionCall part is present', () => {
    expect(geminiBinding.extractToolCalls(maxTokensWithFunctionCall)).toEqual([]);
  });

  it('does not extract tool calls when finishReason is MALFORMED_FUNCTION_CALL, even if a functionCall part is present', () => {
    expect(geminiBinding.extractToolCalls(malformedFunctionCall)).toEqual([]);
  });

  it('synthesizes a stable id when functionCall.id is missing', () => {
    const noId = response([{ functionCall: { name: 'get_weather', args: {} } }]);
    const [call] = geminiBinding.extractToolCalls(noId);
    expect(call!.toolCallId).toBe('get_weather-0');
  });

  it('is done exactly when there are no functionCall parts', () => {
    expect(geminiBinding.isDone(finalResponse)).toBe(true);
    expect(geminiBinding.isDone(toolCallResponse)).toBe(false);
  });

  it('folds the assistant turn as the candidate content', () => {
    const msg = geminiBinding.toAssistantMessage(toolCallResponse);
    expect(msg.role).toBe('model');
    expect(msg.parts).toHaveLength(1);
  });

  it('drops functionCall parts when folding an abnormal finish, keeping text parts', () => {
    const msg = geminiBinding.toAssistantMessage(maxTokensWithTextAndFunctionCall);
    expect(msg).toEqual({ role: 'model', parts: [{ text: 'Let me check.' }] });
  });

  it('folds a placeholder text part when an abnormal finish has only functionCall parts', () => {
    const msg = geminiBinding.toAssistantMessage(maxTokensWithFunctionCall);
    expect(msg).toEqual({ role: 'model', parts: [{ text: '[response truncated]' }] });
  });

  it('folds a placeholder text part when a STOP turn has empty parts', () => {
    const msg = geminiBinding.toAssistantMessage(stopWithEmptyParts);
    expect(msg).toEqual({ role: 'model', parts: [{ text: '[response truncated]' }] });
  });

  it('folds a placeholder text part when candidates are empty', () => {
    const empty = { candidates: [] } as unknown as GenerateContentResponse;
    expect(geminiBinding.toAssistantMessage(empty)).toEqual({
      role: 'model',
      parts: [{ text: '[response truncated]' }],
    });
  });

  it('formats tool results as functionResponse parts in one user message', () => {
    const msg = geminiBinding.toToolResultMessage([
      { toolCallId: 'fc_1', toolName: 'get_weather', result: '72°F', isError: false },
      { toolCallId: 'fc_2', toolName: 'x', result: 'failed', isError: true },
    ]) as Content;
    expect(msg.role).toBe('user');
    expect(msg.parts).toEqual([
      { functionResponse: { id: 'fc_1', name: 'get_weather', response: { result: '72°F' } } },
      { functionResponse: { id: 'fc_2', name: 'x', response: { error: 'failed' } } },
    ]);
  });

  it('maps tool definitions to a functionDeclarations Tool', () => {
    const t = tool({
      name: 'get_weather',
      description: 'Get weather',
      schema: z.object({ location: z.string() }),
      jsonSchema: { type: 'object', properties: { location: { type: 'string' } } },
      execute: () => '',
    });
    const [geminiTool] = toGeminiTools([t]);
    expect(geminiTool!.functionDeclarations).toHaveLength(1);
    expect(geminiTool!.functionDeclarations![0]!.name).toBe('get_weather');
  });

  it('drives a full runAgent round-trip with scripted Gemini responses', async () => {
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
      binding: geminiBinding,
      callModel: (messages) => {
        expectTypeOf(messages).toEqualTypeOf<Content[]>();
        return Promise.resolve(script[i++]!);
      },
      tools: [weather],
      initialMessages: [{ role: 'user', parts: [{ text: 'Weather in SF?' }] }],
    });
    expect(result.reason).toBe('done');
    expect(result.messages).toHaveLength(4);
  });
});

describe('geminiBinding.classifyOutcome', () => {
  it('classifies STOP with functionCall parts as tool_calls', () => {
    expect(geminiBinding.classifyOutcome!(toolCallResponse)).toEqual({
      status: 'tool_calls',
      finishReason: 'STOP',
    });
  });

  it('classifies STOP without functionCall parts as success', () => {
    expect(geminiBinding.classifyOutcome!(finalResponse)).toEqual({
      status: 'success',
      finishReason: 'STOP',
    });
  });

  it.each([
    ['MAX_TOKENS', 'incomplete'],
    ['SAFETY', 'refused'],
    ['RECITATION', 'refused'],
    ['BLOCKLIST', 'refused'],
    ['PROHIBITED_CONTENT', 'refused'],
    ['SPII', 'refused'],
    ['IMAGE_SAFETY', 'refused'],
    ['IMAGE_PROHIBITED_CONTENT', 'refused'],
    ['IMAGE_RECITATION', 'refused'],
    ['MALFORMED_FUNCTION_CALL', 'unknown'],
    ['UNEXPECTED_TOOL_CALL', 'unknown'],
    ['LANGUAGE', 'unknown'],
    ['OTHER', 'unknown'],
    ['FINISH_REASON_UNSPECIFIED', 'unknown'],
  ] as const)('classifies finishReason %s as %s', (finishReason, status) => {
    expect(geminiBinding.classifyOutcome!(response([{ text: 'x' }], finishReason))).toEqual({
      status,
      finishReason,
    });
  });

  it('classifies a candidate without a finishReason as unknown', () => {
    const noReason = {
      candidates: [{ content: { role: 'model', parts: [{ text: 'x' }] }, index: 0 }],
    } as unknown as GenerateContentResponse;
    expect(geminiBinding.classifyOutcome!(noReason)).toEqual({
      status: 'unknown',
      finishReason: undefined,
    });
  });

  it('classifies a blocked prompt (no candidates) as refused with its block reason', () => {
    const blocked = {
      candidates: [],
      promptFeedback: { blockReason: 'PROHIBITED_CONTENT' },
    } as unknown as GenerateContentResponse;
    expect(geminiBinding.classifyOutcome!(blocked)).toEqual({
      status: 'refused',
      finishReason: 'PROHIBITED_CONTENT',
    });
  });

  it('classifies no candidates and no block reason as unknown', () => {
    expect(geminiBinding.classifyOutcome!({} as GenerateContentResponse)).toEqual({
      status: 'unknown',
      finishReason: undefined,
    });
  });

  it.each([
    ['success', finalResponse, 'STOP'],
    ['incomplete', maxTokensWithFunctionCall, 'MAX_TOKENS'],
    ['refused', response([{ text: 'partial' }], 'SAFETY'), 'SAFETY'],
    ['unknown', malformedFunctionCall, 'MALFORMED_FUNCTION_CALL'],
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
        binding: geminiBinding,
        callModel: () => Promise.resolve(terminal),
        tools: [weather],
        initialMessages: [{ role: 'user', parts: [{ text: 'Weather in SF?' }] }],
      });
      expect(executed).toBe(0);
      expect(result.reason).toBe('done');
      expect(outcomeOf(geminiBinding, terminal)).toEqual({ status, finishReason });
      expect(result.lastResponse).toBe(terminal);
      expect(result.messages).toHaveLength(2);
    },
  );
});

describe('geminiBinding edge cases', () => {
  const noCandidates = {} as GenerateContentResponse;
  const emptyCandidates = { candidates: [] } as unknown as GenerateContentResponse;
  const candidateWithoutContent = {
    candidates: [{ finishReason: 'STOP', index: 0 }],
  } as unknown as GenerateContentResponse;
  const contentWithoutParts = (finishReason: string) =>
    ({
      candidates: [{ content: { role: 'model' }, finishReason, index: 0 }],
    }) as unknown as GenerateContentResponse;

  it.each([
    ['no candidates field', noCandidates],
    ['an empty candidates array', emptyCandidates],
    ['a candidate without content', candidateWithoutContent],
    ['content without parts', contentWithoutParts('STOP')],
  ])('is done and extracts nothing with %s', (_label, r) => {
    expect(geminiBinding.isDone(r)).toBe(true);
    expect(geminiBinding.extractToolCalls(r)).toEqual([]);
  });

  it('uses an empty tool name, and an id built from it, when functionCall.name is missing', () => {
    expect(geminiBinding.extractToolCalls(response([{ functionCall: { args: {} } }]))).toEqual([
      { toolCallId: '-0', toolName: '', rawArgs: {} },
    ]);
  });

  it('folds a STOP tool-call turn as the candidate content, functionCall parts included', () => {
    expect(geminiBinding.toAssistantMessage(toolCallResponse)).toEqual({
      role: 'model',
      parts: [{ functionCall: { id: 'fc_1', name: 'get_weather', args: { location: 'SF' } } }],
    });
  });

  it('folds a placeholder when there is no candidates field', () => {
    expect(geminiBinding.toAssistantMessage(noCandidates)).toEqual({
      role: 'model',
      parts: [{ text: '[response truncated]' }],
    });
  });

  it('folds a placeholder for a STOP turn whose content has no parts', () => {
    expect(geminiBinding.toAssistantMessage(contentWithoutParts('STOP'))).toEqual({
      role: 'model',
      parts: [{ text: '[response truncated]' }],
    });
  });

  it('folds a placeholder for an abnormal finish whose content has no parts', () => {
    expect(geminiBinding.toAssistantMessage(contentWithoutParts('MAX_TOKENS'))).toEqual({
      role: 'model',
      parts: [{ text: '[response truncated]' }],
    });
  });
});
