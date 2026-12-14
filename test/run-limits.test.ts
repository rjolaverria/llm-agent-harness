import type { StandardSchemaV1 } from '@standard-schema/spec';
import { describe, expect, it } from 'vitest';
import { z } from 'zod';
import { runAgent, type AgentStep } from '../src/run.js';
import { tool } from '../src/tool.js';
import type { ToolContext, ToolResultItem } from '../src/types.js';
import {
  fakeBinding,
  finalAnswer,
  scriptedModel,
  toolTurn,
  type FakeMessage,
  type FakeResponse,
} from './fake.js';

const initialMessages: FakeMessage[] = [{ kind: 'user', text: 'hi' }];

/** The tool results the model saw on its `index`-th call. */
function resultsSeen(calls: FakeMessage[][], index: number): ToolResultItem[] {
  const fold = calls[index]!.at(-1) as Extract<FakeMessage, { kind: 'tool_results' }>;
  return fold.results;
}

/** A tool that records each start and finishes when `release(name)` is called. */
function gatedTools(names: string[]) {
  const events: string[] = [];
  const contexts: ToolContext[] = [];
  const releases = new Map<string, () => void>();
  let inFlight = 0;
  let maxInFlight = 0;
  const defs = names.map((name) =>
    tool({
      name,
      description: name,
      schema: z.object({}),
      jsonSchema: { type: 'object' },
      execute: async (_args, ctx) => {
        contexts.push(ctx);
        events.push(`start ${name}`);
        inFlight += 1;
        maxInFlight = Math.max(maxInFlight, inFlight);
        await new Promise<void>((resolve) => {
          releases.set(name, resolve);
        });
        inFlight -= 1;
        events.push(`end ${name}`);
        return `${name} done`;
      },
    }),
  );
  return {
    defs,
    events,
    contexts,
    maxInFlight: () => maxInFlight,
    release: (name: string) => {
      releases.get(name)!();
    },
    started: (name: string) => releases.has(name),
  };
}

/** Lets pending promise callbacks run. */
async function flush(): Promise<void> {
  for (let i = 0; i < 10; i++) {
    await Promise.resolve();
  }
}

function countingTool(name: string) {
  const runs: string[] = [];
  const def = tool({
    name,
    description: name,
    schema: z.object({}),
    jsonSchema: { type: 'object' },
    execute: (_args, ctx) => {
      runs.push(ctx.toolCallId);
      return 'ok';
    },
  });
  return { def, runs };
}

const budgetText = (name: string, max: number) =>
  `Tool "${name}" was not run: this run's budget of ${String(max)} tool requests is used up.`;
const cancelledText = (name: string) => `Tool "${name}" was not run: the run was cancelled.`;

describe('maxToolRequests', () => {
  it('starts only the calls within the budget and tells the model about the rest', async () => {
    const { def, runs } = countingTool('t');
    const { callModel, calls } = scriptedModel([
      toolTurn(
        { id: 'c1', name: 't', args: {} },
        { id: 'c2', name: 't', args: {} },
        { id: 'c3', name: 't', args: {} },
      ),
      finalAnswer('done'),
    ]);
    const result = await runAgent({
      binding: fakeBinding,
      callModel,
      tools: [def],
      initialMessages,
      maxToolRequests: 2,
    });
    expect(runs).toEqual(['c1', 'c2']);
    expect(resultsSeen(calls, 1)).toEqual([
      { toolCallId: 'c1', toolName: 't', result: 'ok', isError: false },
      { toolCallId: 'c2', toolName: 't', result: 'ok', isError: false },
      { toolCallId: 'c3', toolName: 't', result: budgetText('t', 2), isError: false },
    ]);
    expect(result.reason).toBe('done');
    expect(result.toolCallsMade).toBe(3);
    expect(result.toolCallsDispatched).toBe(2);
  });

  it('counts the budget across turns', async () => {
    const { def, runs } = countingTool('t');
    const { callModel, calls } = scriptedModel([
      toolTurn({ id: 'c1', name: 't', args: {} }, { id: 'c2', name: 't', args: {} }),
      toolTurn({ id: 'c3', name: 't', args: {} }, { id: 'c4', name: 't', args: {} }),
      toolTurn({ id: 'c5', name: 't', args: {} }),
      finalAnswer('done'),
    ]);
    const result = await runAgent({
      binding: fakeBinding,
      callModel,
      tools: [def],
      initialMessages,
      maxToolRequests: 3,
    });
    expect(runs).toEqual(['c1', 'c2', 'c3']);
    expect(resultsSeen(calls, 2).map((r) => r.result)).toEqual(['ok', budgetText('t', 3)]);
    expect(resultsSeen(calls, 3).map((r) => r.result)).toEqual([budgetText('t', 3)]);
    expect(result.toolCallsMade).toBe(5);
    expect(result.toolCallsDispatched).toBe(3);
  });

  it('admits calls in model order before any starts, so a blocked call still uses its slot', async () => {
    const { def, runs } = countingTool('t');
    const guarded: string[] = [];
    const { callModel, calls } = scriptedModel([
      toolTurn({ id: 'c1', name: 't', args: {} }, { id: 'c2', name: 't', args: {} }),
      finalAnswer('done'),
    ]);
    const result = await runAgent({
      binding: fakeBinding,
      callModel,
      tools: [def],
      initialMessages,
      maxToolRequests: 1,
      beforeToolCall: (call) => {
        guarded.push(call.toolCallId);
        return { block: 'no' };
      },
    });
    expect(guarded).toEqual(['c1']);
    expect(runs).toEqual([]);
    expect(resultsSeen(calls, 1).map((r) => r.result)).toEqual(['no', budgetText('t', 1)]);
    expect(result.toolCallsDispatched).toBe(0);
  });

  it('skips validation and the unknown-tool check for calls over the budget', async () => {
    const { def } = countingTool('t');
    const { callModel, calls } = scriptedModel([
      toolTurn({ id: 'c1', name: 'missing', args: 'bad' }),
      finalAnswer('done'),
    ]);
    await runAgent({
      binding: fakeBinding,
      callModel,
      tools: [def],
      initialMessages,
      maxToolRequests: 0,
    });
    expect(resultsSeen(calls, 1)).toEqual([
      { toolCallId: 'c1', toolName: 'missing', result: budgetText('missing', 0), isError: false },
    ]);
  });

  it('does not count budget refusals as tool errors', async () => {
    const { def } = countingTool('t');
    const { callModel } = scriptedModel([
      toolTurn({ id: 'c1', name: 't', args: {} }, { id: 'c2', name: 't', args: {} }),
      finalAnswer('done'),
    ]);
    const result = await runAgent({
      binding: fakeBinding,
      callModel,
      tools: [def],
      initialMessages,
      maxToolRequests: 0,
      maxToolErrors: 0,
    });
    expect(result.reason).toBe('done');
  });

  it('runs every call when no budget is set', async () => {
    const { def, runs } = countingTool('t');
    const { callModel } = scriptedModel([
      toolTurn(
        ...Array.from({ length: 25 }, (_, i) => ({ id: `c${String(i)}`, name: 't', args: {} })),
      ),
      finalAnswer('done'),
    ]);
    const result = await runAgent({
      binding: fakeBinding,
      callModel,
      tools: [def],
      initialMessages,
    });
    expect(runs).toHaveLength(25);
    expect(result.toolCallsDispatched).toBe(25);
  });

  it('accepts Infinity and zero', async () => {
    const { def } = countingTool('t');
    for (const maxToolRequests of [Infinity, 0]) {
      const { callModel } = scriptedModel([finalAnswer('done')]);
      const result = await runAgent({
        binding: fakeBinding,
        callModel,
        tools: [def],
        initialMessages,
        maxToolRequests,
      });
      expect(result.reason).toBe('done');
    }
  });

  it.each([-1, 1.5, NaN])('rejects maxToolRequests %s', async (maxToolRequests) => {
    const { callModel } = scriptedModel([finalAnswer('done')]);
    await expect(
      runAgent({ binding: fakeBinding, callModel, tools: [], initialMessages, maxToolRequests }),
    ).rejects.toThrow('runAgent: maxToolRequests must be an integer >= 0 or Infinity');
  });
});

describe('toolConcurrency', () => {
  it('keeps at most the limit in flight, starting in model order and keeping result order', async () => {
    const gate = gatedTools(['a', 'b', 'c', 'd']);
    const { callModel, calls } = scriptedModel([
      toolTurn(
        { id: 'c1', name: 'a', args: {} },
        { id: 'c2', name: 'b', args: {} },
        { id: 'c3', name: 'c', args: {} },
        { id: 'c4', name: 'd', args: {} },
      ),
      finalAnswer('done'),
    ]);
    const run = runAgent({
      binding: fakeBinding,
      callModel,
      tools: gate.defs,
      initialMessages,
      toolConcurrency: 2,
    });
    await flush();
    expect(gate.events).toEqual(['start a', 'start b']);
    gate.release('b');
    await flush();
    expect(gate.events).toEqual(['start a', 'start b', 'end b', 'start c']);
    gate.release('a');
    await flush();
    gate.release('c');
    await flush();
    gate.release('d');
    const result = await run;
    expect(gate.maxInFlight()).toBe(2);
    expect(resultsSeen(calls, 1).map((r) => r.result)).toEqual([
      'a done',
      'b done',
      'c done',
      'd done',
    ]);
    expect(result.toolCallsDispatched).toBe(4);
  });

  it('runs calls one at a time with a limit of 1', async () => {
    const gate = gatedTools(['a', 'b']);
    const guarded: string[] = [];
    const { callModel } = scriptedModel([
      toolTurn({ id: 'c1', name: 'a', args: {} }, { id: 'c2', name: 'b', args: {} }),
      finalAnswer('done'),
    ]);
    const run = runAgent({
      binding: fakeBinding,
      callModel,
      tools: gate.defs,
      initialMessages,
      toolConcurrency: 1,
      beforeToolCall: (call) => {
        guarded.push(call.toolCallId);
      },
    });
    await flush();
    expect(guarded).toEqual(['c1']);
    gate.release('a');
    await flush();
    expect(guarded).toEqual(['c1', 'c2']);
    gate.release('b');
    await run;
    expect(gate.events).toEqual(['start a', 'end a', 'start b', 'end b']);
  });

  it('starts every call of a turn together by default', async () => {
    const gate = gatedTools(['a', 'b', 'c']);
    const { callModel } = scriptedModel([
      toolTurn(
        { id: 'c1', name: 'a', args: {} },
        { id: 'c2', name: 'b', args: {} },
        { id: 'c3', name: 'c', args: {} },
      ),
      finalAnswer('done'),
    ]);
    const run = runAgent({ binding: fakeBinding, callModel, tools: gate.defs, initialMessages });
    await flush();
    expect(gate.events).toEqual(['start a', 'start b', 'start c']);
    gate.release('a');
    gate.release('b');
    gate.release('c');
    await run;
    expect(gate.maxInFlight()).toBe(3);
  });

  it('never starts more than the budget allows, whatever the concurrency', async () => {
    const gate = gatedTools(['a', 'b', 'c']);
    const { callModel } = scriptedModel([
      toolTurn(
        { id: 'c1', name: 'a', args: {} },
        { id: 'c2', name: 'b', args: {} },
        { id: 'c3', name: 'c', args: {} },
      ),
      finalAnswer('done'),
    ]);
    const run = runAgent({
      binding: fakeBinding,
      callModel,
      tools: gate.defs,
      initialMessages,
      maxToolRequests: 2,
      toolConcurrency: 2,
    });
    await flush();
    gate.release('a');
    await flush();
    expect(gate.started('c')).toBe(false);
    gate.release('b');
    const result = await run;
    expect(gate.events).toEqual(['start a', 'start b', 'end a', 'end b']);
    expect(result.toolCallsDispatched).toBe(2);
  });

  it('accepts Infinity', async () => {
    const { callModel } = scriptedModel([finalAnswer('done')]);
    const result = await runAgent({
      binding: fakeBinding,
      callModel,
      tools: [],
      initialMessages,
      toolConcurrency: Infinity,
    });
    expect(result.reason).toBe('done');
  });

  it.each([0, -1, 1.5, NaN])('rejects toolConcurrency %s', async (toolConcurrency) => {
    const { callModel } = scriptedModel([finalAnswer('done')]);
    await expect(
      runAgent({ binding: fakeBinding, callModel, tools: [], initialMessages, toolConcurrency }),
    ).rejects.toThrow('runAgent: toolConcurrency must be an integer >= 1 or Infinity');
  });
});

describe('a rejecting beforeToolCall with toolConcurrency', () => {
  it('starts no further call, lets running calls settle, then rejects', async () => {
    const gate = gatedTools(['a', 'b', 'c']);
    const { callModel } = scriptedModel([
      toolTurn(
        { id: 'c1', name: 'a', args: {} },
        { id: 'c2', name: 'b', args: {} },
        { id: 'c3', name: 'c', args: {} },
      ),
      finalAnswer('never reached'),
    ]);
    let rejected = false;
    const run = runAgent({
      binding: fakeBinding,
      callModel,
      tools: gate.defs,
      initialMessages,
      toolConcurrency: 2,
      beforeToolCall: async (call) => {
        await Promise.resolve();
        if (call.toolCallId === 'c1') {
          throw new Error('guard broke');
        }
      },
    }).catch((error: unknown) => {
      rejected = true;
      throw error;
    });
    await flush();
    expect(gate.events).toEqual(['start b']);
    expect(rejected).toBe(false);
    gate.release('b');
    await expect(run).rejects.toThrow('guard broke');
    expect(gate.events).toEqual(['start b', 'end b']);
    expect(gate.started('c')).toBe(false);
  });

  it('rethrows the first rejection when several calls reject', async () => {
    const { def } = countingTool('t');
    const { callModel } = scriptedModel([
      toolTurn({ id: 'c1', name: 't', args: {} }, { id: 'c2', name: 't', args: {} }),
      finalAnswer('never reached'),
    ]);
    await expect(
      runAgent({
        binding: fakeBinding,
        callModel,
        tools: [def],
        initialMessages,
        toolConcurrency: 2,
        beforeToolCall: async (call) => {
          if (call.toolCallId === 'c1') {
            await flush();
            throw new Error('later');
          }
          throw new Error('sooner');
        },
      }),
    ).rejects.toThrow('sooner');
  });
});

describe('a rejecting beforeToolCall with unlimited concurrency', () => {
  it('rejects at once, without waiting for a sibling call that never settles', async () => {
    const gate = gatedTools(['a', 'b']);
    const { callModel } = scriptedModel([
      toolTurn({ id: 'c1', name: 'a', args: {} }, { id: 'c2', name: 'b', args: {} }),
      finalAnswer('never reached'),
    ]);
    const run = runAgent({
      binding: fakeBinding,
      callModel,
      tools: gate.defs,
      initialMessages,
      beforeToolCall: async (call) => {
        await Promise.resolve();
        if (call.toolCallId === 'c1') {
          throw new Error('guard broke');
        }
      },
    });
    // Tool b starts and is never released.
    await expect(run).rejects.toThrow('guard broke');
    expect(gate.events).toEqual(['start b']);
  });
});

describe('cancellation during a tool batch', () => {
  it('starts no queued call after the abort and lets the running call finish', async () => {
    const controller = new AbortController();
    const gate = gatedTools(['a', 'b']);
    const steps: AgentStep<FakeResponse>[] = [];
    const { callModel } = scriptedModel([
      toolTurn({ id: 'c1', name: 'a', args: {} }, { id: 'c2', name: 'b', args: {} }),
      finalAnswer('never reached'),
    ]);
    const run = runAgent({
      binding: fakeBinding,
      callModel,
      tools: gate.defs,
      initialMessages,
      toolConcurrency: 1,
      signal: controller.signal,
      onStep: (step) => {
        steps.push(step);
      },
    });
    await flush();
    controller.abort();
    expect(gate.contexts[0]!.signal?.aborted).toBe(true);
    gate.release('a');
    const result = await run;
    expect(gate.events).toEqual(['start a', 'end a']);
    expect(result.reason).toBe('aborted');
    expect(result.toolCallsMade).toBe(2);
    expect(result.toolCallsDispatched).toBe(1);
    expect(result.messages.at(-1)).toEqual({
      kind: 'tool_results',
      results: [
        { toolCallId: 'c1', toolName: 'a', result: 'a done', isError: false },
        { toolCallId: 'c2', toolName: 'b', result: cancelledText('b'), isError: false },
      ],
    });
    expect(steps).toHaveLength(1);
    expect(steps[0]!.willStop).toBe(true);
    expect(steps[0]!.toolCallsDispatched).toBe(1);
  });

  it('does not call beforeToolCall for a queued call after the abort', async () => {
    const controller = new AbortController();
    const gate = gatedTools(['a', 'b']);
    const guarded: string[] = [];
    const { callModel } = scriptedModel([
      toolTurn({ id: 'c1', name: 'a', args: {} }, { id: 'c2', name: 'b', args: {} }),
      finalAnswer('never reached'),
    ]);
    const run = runAgent({
      binding: fakeBinding,
      callModel,
      tools: gate.defs,
      initialMessages,
      toolConcurrency: 1,
      signal: controller.signal,
      beforeToolCall: (call) => {
        guarded.push(call.toolCallId);
      },
    });
    await flush();
    controller.abort();
    gate.release('a');
    await run;
    expect(guarded).toEqual(['c1']);
  });

  it('counts a call whose tool throws as dispatched', async () => {
    const def = tool({
      name: 'boom',
      description: 'boom',
      schema: z.object({}),
      jsonSchema: { type: 'object' },
      execute: () => {
        throw new Error('nope');
      },
    });
    const { callModel } = scriptedModel([
      toolTurn({ id: 'c1', name: 'boom', args: {} }),
      finalAnswer('done'),
    ]);
    const result = await runAgent({
      binding: fakeBinding,
      callModel,
      tools: [def],
      initialMessages,
    });
    expect(result.toolCallsDispatched).toBe(1);
  });

  it('does not run a call whose beforeToolCall resolves after the abort', async () => {
    const controller = new AbortController();
    const { def, runs } = countingTool('t');
    const { callModel, calls } = scriptedModel([
      // Invalid args: without the post-guard check the result would be a validation error.
      toolTurn({ id: 'c1', name: 't', args: 'not an object' }),
      finalAnswer('never reached'),
    ]);
    const result = await runAgent({
      binding: fakeBinding,
      callModel,
      tools: [def],
      initialMessages,
      signal: controller.signal,
      beforeToolCall: async () => {
        await Promise.resolve();
        controller.abort();
      },
    });
    expect(runs).toEqual([]);
    expect(calls).toHaveLength(1);
    expect(result.messages.at(-1)).toEqual({
      kind: 'tool_results',
      results: [{ toolCallId: 'c1', toolName: 't', result: cancelledText('t'), isError: false }],
    });
  });

  it('keeps a block that beforeToolCall returns after the abort', async () => {
    const controller = new AbortController();
    const { def } = countingTool('t');
    const { callModel } = scriptedModel([
      toolTurn({ id: 'c1', name: 't', args: {} }),
      finalAnswer('never reached'),
    ]);
    const result = await runAgent({
      binding: fakeBinding,
      callModel,
      tools: [def],
      initialMessages,
      signal: controller.signal,
      beforeToolCall: () => {
        controller.abort();
        return { block: 'blocked' };
      },
    });
    expect(result.messages.at(-1)).toEqual({
      kind: 'tool_results',
      results: [{ toolCallId: 'c1', toolName: 't', result: 'blocked', isError: false }],
    });
  });

  it('does not run a call whose validation resolves after the abort', async () => {
    const controller = new AbortController();
    const runs: unknown[] = [];
    const schema: StandardSchemaV1<unknown, unknown> = {
      '~standard': {
        version: 1,
        vendor: 'test',
        validate: async (value) => {
          await Promise.resolve();
          controller.abort();
          return { value };
        },
      },
    };
    const def = tool({
      name: 't',
      description: 't',
      schema,
      jsonSchema: { type: 'object' },
      execute: (args) => {
        runs.push(args);
        return 'ok';
      },
    });
    const { callModel } = scriptedModel([
      toolTurn({ id: 'c1', name: 't', args: {} }),
      finalAnswer('never reached'),
    ]);
    const result = await runAgent({
      binding: fakeBinding,
      callModel,
      tools: [def],
      initialMessages,
      signal: controller.signal,
    });
    expect(runs).toEqual([]);
    expect(result.reason).toBe('aborted');
    expect(result.toolCallsDispatched).toBe(0);
    expect(result.messages.at(-1)).toEqual({
      kind: 'tool_results',
      results: [{ toolCallId: 'c1', toolName: 't', result: cancelledText('t'), isError: false }],
    });
  });

  it('reports willStop false and the dispatch count for an ordinary tool turn', async () => {
    const controller = new AbortController();
    const { def } = countingTool('t');
    const steps: AgentStep<FakeResponse>[] = [];
    const { callModel } = scriptedModel([
      toolTurn({ id: 'c1', name: 't', args: {} }, { id: 'c2', name: 'missing', args: {} }),
      finalAnswer('done'),
    ]);
    await runAgent({
      binding: fakeBinding,
      callModel,
      tools: [def],
      initialMessages,
      signal: controller.signal,
      onStep: (step) => {
        steps.push(step);
      },
    });
    expect(steps.map((s) => [s.willStop, s.toolCallsDispatched])).toEqual([
      [false, 1],
      [true, 0],
    ]);
  });
});
