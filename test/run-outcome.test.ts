import { describe, expect, expectTypeOf, it } from 'vitest';
import { z } from 'zod';
import { outcomeOf, runAgent, type RunAgentResult } from '../src/run.js';
import { tool } from '../src/tool.js';
import type { ModelOutcome, ModelOutcomeStatus, ProviderBinding } from '../src/types.js';
import {
  fakeBinding,
  finalAnswer,
  scriptedModel,
  toolTurn,
  type FakeMessage,
  type FakeResponse,
} from './fake.js';

/** A fake response that also carries the outcome a classifying binding reports for it. */
type ClassifiedResponse = FakeResponse & { outcome: ModelOutcome };

const classifiedBinding: ProviderBinding<ClassifiedResponse, FakeMessage> = {
  extractToolCalls: (r) => fakeBinding.extractToolCalls(r),
  isDone: (r) => fakeBinding.isDone(r),
  toAssistantMessage: (r) => fakeBinding.toAssistantMessage(r),
  toToolResultMessage: (results) => fakeBinding.toToolResultMessage(results),
  classifyOutcome: (r) => r.outcome,
};

const classified = (response: FakeResponse, status: ModelOutcomeStatus): ClassifiedResponse => ({
  ...response,
  outcome: { status, finishReason: `raw_${status}` },
});

const initialMessages: FakeMessage[] = [{ kind: 'user', text: 'hi' }];

function countingEcho() {
  const calls: string[] = [];
  const echo = tool({
    name: 'echo',
    description: 'Echoes the input back',
    schema: z.object({ text: z.string() }),
    jsonSchema: { type: 'object', properties: { text: { type: 'string' } }, required: ['text'] },
    execute: ({ text }) => {
      calls.push(text);
      return `echo: ${text}`;
    },
  });
  return { echo, calls };
}

describe('outcomeOf without classifyOutcome', () => {
  it('derives success from isDone, even when tool calls are present', () => {
    const response = { ...toolTurn({ id: 'c1', name: 'echo', args: {} }), done: true };
    expect(outcomeOf(fakeBinding, response)).toEqual({
      status: 'success',
      finishReason: undefined,
    });
  });

  it('derives tool_calls when tool calls are extracted and the turn is not done', () => {
    expect(outcomeOf(fakeBinding, toolTurn({ id: 'c1', name: 'echo', args: {} }))).toEqual({
      status: 'tool_calls',
      finishReason: undefined,
    });
  });

  it('derives unknown when the turn is not done and requests no tools', () => {
    expect(outcomeOf(fakeBinding, { toolCalls: [], text: 'cut', done: false })).toEqual({
      status: 'unknown',
      finishReason: undefined,
    });
  });
});

describe('outcomeOf with classifyOutcome', () => {
  it("returns the binding's classification instead of deriving one", () => {
    const response = classified(finalAnswer('x'), 'refused');
    expect(outcomeOf(classifiedBinding, response)).toEqual({
      status: 'refused',
      finishReason: 'raw_refused',
    });
  });
});

describe('runAgent and classifyOutcome', () => {
  it.each(['success', 'incomplete', 'refused', 'unknown'] as const)(
    'runs the calls extractToolCalls returns even when classifyOutcome says %s',
    async (status) => {
      const { echo, calls } = countingEcho();
      const { callModel } = scriptedModel([
        classified(toolTurn({ id: 'c1', name: 'echo', args: { text: 'a' } }), status),
        classified(finalAnswer('done'), 'success'),
      ]);
      const result = await runAgent({
        binding: classifiedBinding,
        callModel,
        tools: [echo],
        initialMessages,
      });
      expect(calls).toEqual(['a']);
      expect(result.reason).toBe('done');
      expect(result.turns).toBe(2);
      expect(result.toolCallsMade).toBe(1);
    },
  );

  it('never calls classifyOutcome', async () => {
    let classifications = 0;
    const counting: ProviderBinding<ClassifiedResponse, FakeMessage> = {
      ...classifiedBinding,
      classifyOutcome: (r) => {
        classifications += 1;
        return r.outcome;
      },
    };
    const { echo } = countingEcho();
    const { callModel } = scriptedModel([
      classified(toolTurn({ id: 'c1', name: 'echo', args: { text: 'a' } }), 'tool_calls'),
      classified(finalAnswer('done'), 'success'),
    ]);
    await runAgent({ binding: counting, callModel, tools: [echo], initialMessages });
    expect(classifications).toBe(0);
  });

  it('leaves the result without an outcome field', async () => {
    const { callModel } = scriptedModel([classified(finalAnswer('hi'), 'success')]);
    const result = await runAgent({
      binding: classifiedBinding,
      callModel,
      tools: [],
      initialMessages,
    });
    expect('outcome' in result).toBe(false);
  });

  it('lets a caller classify lastResponse with outcomeOf', async () => {
    const { callModel } = scriptedModel([classified(finalAnswer('cut'), 'incomplete')]);
    const result = await runAgent({
      binding: classifiedBinding,
      callModel,
      tools: [],
      initialMessages,
    });
    expect(result.lastResponse).toBeDefined();
    if (result.lastResponse !== undefined) {
      expect(outcomeOf(classifiedBinding, result.lastResponse)).toEqual({
        status: 'incomplete',
        finishReason: 'raw_incomplete',
      });
    }
  });
});

describe('outcome types stay backward compatible', () => {
  it('adds no outcome field to RunAgentResult', () => {
    expectTypeOf<RunAgentResult<FakeResponse, FakeMessage>>().not.toHaveProperty('outcome');
  });

  it('types outcomeOf as returning a ModelOutcome', () => {
    expectTypeOf(outcomeOf(fakeBinding, finalAnswer('x'))).toEqualTypeOf<ModelOutcome>();
  });

  it('still accepts a result object built as before', () => {
    const legacy: RunAgentResult<FakeResponse, FakeMessage> = {
      messages: [],
      lastResponse: undefined,
      reason: 'done',
      turns: 0,
      toolCallsMade: 0,
      durationMs: 0,
    };
    expectTypeOf(legacy).toEqualTypeOf<RunAgentResult<FakeResponse, FakeMessage>>();
  });

  it('still accepts a binding without classifyOutcome', () => {
    const legacy: ProviderBinding<FakeResponse, FakeMessage> = {
      extractToolCalls: () => [],
      isDone: () => true,
      toAssistantMessage: (r) => ({ kind: 'assistant', response: r }),
      toToolResultMessage: (results) => ({ kind: 'tool_results', results }),
    };
    expectTypeOf(legacy).toExtend<ProviderBinding<FakeResponse, FakeMessage>>();
  });
});
