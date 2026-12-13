import { describe, expect, expectTypeOf, it } from 'vitest';
import { z } from 'zod';
import { runAgent, type AgentStep } from '../src/run.js';
import { tool } from '../src/tool.js';
import type { MultiMessageProviderBinding, ProviderBinding, ToolContext } from '../src/types.js';
import {
  fakeBinding,
  finalAnswer,
  scriptedModel,
  toolTurn,
  type FakeMessage,
  type FakeResponse,
} from './fake.js';

const initialMessages: FakeMessage[] = [{ kind: 'user', text: 'hi' }];

function recordingTool(name: string) {
  const contexts: ToolContext[] = [];
  const def = tool({
    name,
    description: name,
    schema: z.object({}),
    jsonSchema: { type: 'object' },
    execute: (_args, ctx) => {
      contexts.push(ctx);
      return 'ok';
    },
  });
  return { def, contexts };
}

describe('runAgent details', () => {
  it('passes beforeToolCall the tool name, call id and raw args', async () => {
    const { def } = recordingTool('probe');
    const seen: unknown[] = [];
    const { callModel } = scriptedModel([
      toolTurn({ id: 'c1', name: 'probe', args: { raw: true } }),
      finalAnswer('done'),
    ]);
    await runAgent({
      binding: fakeBinding,
      callModel,
      tools: [def],
      initialMessages,
      beforeToolCall: (call) => {
        seen.push(call);
      },
    });
    expect(seen).toEqual([{ toolName: 'probe', toolCallId: 'c1', args: { raw: true } }]);
  });

  it('lists every available tool, comma-separated, for an unknown tool name', async () => {
    const a = recordingTool('alpha');
    const b = recordingTool('beta');
    const { callModel, calls } = scriptedModel([
      toolTurn({ id: 'c1', name: 'nope', args: {} }),
      finalAnswer('done'),
    ]);
    await runAgent({ binding: fakeBinding, callModel, tools: [a.def, b.def], initialMessages });
    const fold = calls[1]![2] as Extract<FakeMessage, { kind: 'tool_results' }>;
    expect(fold.results[0]!.result).toBe('Unknown tool "nope". Available tools: alpha, beta');
  });

  it('gives execute the call id and the run signal', async () => {
    const { def, contexts } = recordingTool('probe');
    const controller = new AbortController();
    const { callModel } = scriptedModel([
      toolTurn({ id: 'c7', name: 'probe', args: {} }),
      finalAnswer('done'),
    ]);
    await runAgent({
      binding: fakeBinding,
      callModel,
      tools: [def],
      initialMessages,
      signal: controller.signal,
    });
    expect(contexts).toHaveLength(1);
    expect(contexts[0]!.toolCallId).toBe('c7');
    expect(contexts[0]!.signal).toBe(controller.signal);
  });

  it('leaves signal off the execute context when the run has none', async () => {
    const { def, contexts } = recordingTool('probe');
    const { callModel } = scriptedModel([
      toolTurn({ id: 'c7', name: 'probe', args: {} }),
      finalAnswer('done'),
    ]);
    await runAgent({ binding: fakeBinding, callModel, tools: [def], initialMessages });
    expect(Object.keys(contexts[0]!)).toEqual(['toolCallId']);
  });

  it('marks willStop on the tool turn that reaches maxTurns, not before', async () => {
    const { def } = recordingTool('probe');
    const steps: AgentStep<FakeResponse>[] = [];
    const { callModel } = scriptedModel([
      toolTurn({ id: 'c1', name: 'probe', args: {} }),
      toolTurn({ id: 'c2', name: 'probe', args: {} }),
    ]);
    const result = await runAgent({
      binding: fakeBinding,
      callModel,
      tools: [def],
      initialMessages,
      maxTurns: 2,
      onStep: (step) => {
        steps.push(step);
      },
    });
    expect(result.reason).toBe('max_turns');
    expect(steps.map((s) => s.willStop)).toEqual([false, true]);
  });

  it('marks willStop on the tool turn that exceeds maxToolErrors, before maxTurns', async () => {
    const steps: AgentStep<FakeResponse>[] = [];
    const { callModel } = scriptedModel([toolTurn({ id: 'c1', name: 'nope', args: {} })]);
    const result = await runAgent({
      binding: fakeBinding,
      callModel,
      tools: [],
      initialMessages,
      maxToolErrors: 0,
      onStep: (step) => {
        steps.push(step);
      },
    });
    expect(result.reason).toBe('max_tool_errors');
    expect(steps.map((s) => s.willStop)).toEqual([true]);
  });
});

describe('bindings that fold a response into several messages', () => {
  const splitBinding: MultiMessageProviderBinding<FakeResponse, FakeMessage> = {
    extractToolCalls: (r) => fakeBinding.extractToolCalls(r),
    isDone: (r) => fakeBinding.isDone(r),
    toToolResultMessage: (results) => fakeBinding.toToolResultMessage(results),
    toAssistantMessages: (r) => [
      { kind: 'user', text: `before ${r.text}` },
      { kind: 'assistant', response: r },
    ],
  };

  it('appends every message, in order, on tool turns and on the final turn', async () => {
    const { def } = recordingTool('probe');
    const first = toolTurn({ id: 'c1', name: 'probe', args: {} });
    const last = finalAnswer('done');
    const { callModel, calls } = scriptedModel([first, last]);
    const result = await runAgent({
      binding: splitBinding,
      callModel,
      tools: [def],
      initialMessages,
    });
    expect(calls[1]).toEqual([
      ...initialMessages,
      { kind: 'user', text: 'before ' },
      { kind: 'assistant', response: first },
      {
        kind: 'tool_results',
        results: [{ toolCallId: 'c1', toolName: 'probe', result: 'ok', isError: false }],
      },
    ]);
    expect(result.messages).toEqual([
      ...calls[1]!,
      { kind: 'user', text: 'before done' },
      { kind: 'assistant', response: last },
    ]);
  });

  it('infers the response and message types from a multi-message binding', async () => {
    const { callModel } = scriptedModel([finalAnswer('done')]);
    const result = await runAgent({
      binding: splitBinding,
      callModel: (messages) => {
        expectTypeOf(messages).toEqualTypeOf<FakeMessage[]>();
        return callModel(messages);
      },
      tools: [],
      initialMessages,
    });
    expectTypeOf(result.messages).toEqualTypeOf<FakeMessage[]>();
    expectTypeOf(result.lastResponse).toEqualTypeOf<FakeResponse | undefined>();
  });

  it('uses toAssistantMessages when a binding has both hooks', async () => {
    const both = { ...splitBinding, toAssistantMessage: fakeBinding.toAssistantMessage };
    const { callModel } = scriptedModel([finalAnswer('done')]);
    const result = await runAgent({ binding: both, callModel, tools: [], initialMessages });
    expect(result.messages).toEqual([
      ...initialMessages,
      { kind: 'user', text: 'before done' },
      { kind: 'assistant', response: finalAnswer('done') },
    ]);
  });
});

describe('a single-message binding whose message type is an array', () => {
  type Parts = string[];
  const partsBinding: ProviderBinding<FakeResponse, Parts> = {
    extractToolCalls: (r) => fakeBinding.extractToolCalls(r),
    isDone: (r) => fakeBinding.isDone(r),
    toAssistantMessage: (r) => ['assistant', r.text],
    toToolResultMessage: (results) => results.map((x) => x.result),
  };

  it('appends the array as one message, not as several', async () => {
    const result = await runAgent({
      binding: partsBinding,
      callModel: () => Promise.resolve(finalAnswer('done')),
      tools: [],
      initialMessages: [['user', 'hi']],
    });
    expect(result.messages).toEqual([
      ['user', 'hi'],
      ['assistant', 'done'],
    ]);
  });

  it('types toAssistantMessage as returning exactly one message', () => {
    expectTypeOf(partsBinding.toAssistantMessage).returns.toEqualTypeOf<Parts>();
  });
});
