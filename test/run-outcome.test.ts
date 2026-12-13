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

describe('runAgent outcome', () => {
  it('reports success for a normal final answer from a binding without classifyOutcome', async () => {
    const { callModel } = scriptedModel([finalAnswer('hi')]);
    const result = await runAgent({ binding: fakeBinding, callModel, tools: [], initialMessages });
    expect(result.reason).toBe('done');
    expect(result.outcome).toEqual({ status: 'success', finishReason: undefined });
  });

  it('reports unknown for a terminal turn that is neither done nor a tool call', async () => {
    const { callModel } = scriptedModel([{ toolCalls: [], text: 'cut', done: false }]);
    const result = await runAgent({ binding: fakeBinding, callModel, tools: [], initialMessages });
    expect(result.reason).toBe('done');
    expect(result.outcome).toEqual({ status: 'unknown', finishReason: undefined });
  });

  it('reports tool_calls when the run stops at max_turns', async () => {
    const { echo } = countingEcho();
    const { callModel } = scriptedModel([
      toolTurn({ id: 'c1', name: 'echo', args: { text: 'a' } }),
    ]);
    const result = await runAgent({
      binding: fakeBinding,
      callModel,
      tools: [echo],
      initialMessages,
      maxTurns: 1,
    });
    expect(result.reason).toBe('max_turns');
    expect(result.outcome).toEqual({ status: 'tool_calls', finishReason: undefined });
  });

  it('omits outcome when no response ever arrived', async () => {
    const result = await runAgent({
      binding: fakeBinding,
      callModel: () => Promise.reject(new Error('network down')),
      tools: [],
      initialMessages,
      retry: () => 'stop',
    });
    expect(result.reason).toBe('error');
    expect(result.lastResponse).toBeUndefined();
    expect('outcome' in result).toBe(false);
  });

  it.each(['success', 'incomplete', 'refused', 'unknown'] as const)(
    'does not start tools on a %s turn that still carries tool calls',
    async (status) => {
      const { echo, calls } = countingEcho();
      const terminal = classified(
        toolTurn({ id: 'c1', name: 'echo', args: { text: 'a' } }),
        status,
      );
      const { callModel, calls: modelCalls } = scriptedModel([terminal]);
      const result = await runAgent({
        binding: classifiedBinding,
        callModel,
        tools: [echo],
        initialMessages,
      });
      expect(calls).toEqual([]);
      expect(modelCalls).toHaveLength(1);
      expect(result.reason).toBe('done');
      expect(result.turns).toBe(1);
      expect(result.toolCallsMade).toBe(0);
      expect(result.outcome).toEqual({ status, finishReason: `raw_${status}` });
      expect(result.messages).toEqual([
        ...initialMessages,
        { kind: 'assistant', response: terminal },
      ]);
    },
  );

  it('runs tools on a tool_calls turn and reports the final turn classification', async () => {
    const { echo, calls } = countingEcho();
    const { callModel } = scriptedModel([
      classified(toolTurn({ id: 'c1', name: 'echo', args: { text: 'a' } }), 'tool_calls'),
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
    expect(result.outcome).toEqual({ status: 'success', finishReason: 'raw_success' });
  });

  it('still treats isDone as terminal when the binding classifies the turn as tool_calls', async () => {
    const { echo, calls } = countingEcho();
    const terminal = classified(
      { ...toolTurn({ id: 'c1', name: 'echo', args: { text: 'a' } }), done: true },
      'tool_calls',
    );
    const { callModel } = scriptedModel([terminal]);
    const result = await runAgent({
      binding: classifiedBinding,
      callModel,
      tools: [echo],
      initialMessages,
    });
    expect(calls).toEqual([]);
    expect(result.reason).toBe('done');
  });
});

describe('outcome types stay backward compatible', () => {
  it('types result.outcome as an optional ModelOutcome', () => {
    expectTypeOf<RunAgentResult<FakeResponse, FakeMessage>['outcome']>().toEqualTypeOf<
      ModelOutcome | undefined
    >();
  });

  it('still accepts a result object built without outcome', () => {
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
