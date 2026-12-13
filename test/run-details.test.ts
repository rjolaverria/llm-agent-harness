import { describe, expect, it } from 'vitest';
import { z } from 'zod';
import { runAgent, type AgentStep } from '../src/run.js';
import { tool } from '../src/tool.js';
import type { ToolContext } from '../src/types.js';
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
