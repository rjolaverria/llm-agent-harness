// Live smoke example for the Anthropic binding. Mirrors the scenario in
// README.md's "Quick start" section, but imports from ../src (not the
// package name) so `npx tsx examples/anthropic.ts` works from a clone
// without a build step first, and adds a main()/console.log wrapper so it's
// runnable end to end. See examples/README.md for the import-style rationale.
//
// Requires: ANTHROPIC_API_KEY
// Run: npx tsx examples/anthropic.ts
import Anthropic from '@anthropic-ai/sdk';
import { z } from 'zod';
import { runAgent, tool } from '../src/index.js';
import { anthropicBinding, toAnthropicTools } from '../src/anthropic.js';

const weatherSchema = z.object({ location: z.string() });
const weather = tool({
  name: 'get_weather',
  description: 'Get the current weather for a location.',
  schema: weatherSchema,
  jsonSchema: z.toJSONSchema(weatherSchema),
  execute: ({ location }) => `The weather in ${location} is sunny and 72°F.`,
});

type Finish =
  | { kind: 'finished' }
  | { kind: 'cut_off'; detail: string }
  | { kind: 'refused'; detail: string }
  | { kind: 'other'; detail: string };

// How the model's last turn ended, read from Anthropic's own stop_reason.
// `result.reason === 'done'` only says why the loop stopped (no tool calls
// left to run); a truncated or refused answer stops the loop the same way.
function finishOf(response: Anthropic.Message | undefined): Finish {
  switch (response?.stop_reason) {
    case 'end_turn':
    case 'stop_sequence':
      return { kind: 'finished' };
    case 'max_tokens':
    case 'model_context_window_exceeded':
      return { kind: 'cut_off', detail: response.stop_reason };
    case 'refusal':
      return { kind: 'refused', detail: response.stop_reason };
    default:
      // e.g. 'pause_turn': a server tool paused the turn and the app should
      // send the response back to let the model continue.
      return { kind: 'other', detail: String(response?.stop_reason) };
  }
}

async function main() {
  const client = new Anthropic();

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

  console.log('reason:', result.reason);
  console.log('turns:', result.turns);

  const finish = finishOf(result.lastResponse);
  switch (finish.kind) {
    case 'finished': {
      const textBlock = result.lastResponse?.content.find((block) => block.type === 'text');
      console.log('final text:', textBlock?.text);
      break;
    }
    case 'cut_off':
      console.warn(`the answer was cut off (${finish.detail}); raise max_tokens or continue`);
      break;
    case 'refused':
      console.warn(`the model declined to answer (${finish.detail})`);
      break;
    case 'other':
      console.warn(`the model stopped for another reason (${finish.detail})`);
      break;
  }

  // A smoke test that never calls the tool proves nothing about the tool
  // loop, and a cut-off or refused answer is not a pass either — fail loudly
  // instead of exiting 0.
  if (result.reason !== 'done' || result.toolCallsMade === 0 || finish.kind !== 'finished') {
    throw new Error(
      `expected a normal finish after at least one tool call, got reason=${result.reason} toolCallsMade=${result.toolCallsMade} finish=${finish.kind}`,
    );
  }
}

main().catch((error: unknown) => {
  console.error(error);
  process.exit(1);
});
