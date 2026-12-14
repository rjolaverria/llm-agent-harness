// Live smoke example for the OpenAI binding (Chat Completions API). Same
// weather-tool scenario as examples/anthropic.ts. Imports from ../src (not
// the package name) so `npx tsx examples/openai.ts` works from a clone
// without a build step first — see examples/README.md.
//
// Requires: OPENAI_API_KEY
// Run: npx tsx examples/openai.ts
import OpenAI from 'openai';
import { z } from 'zod';
import { runAgent, tool } from '../src/index.js';
import { openaiBinding, toOpenAITools } from '../src/openai.js';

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

// How the model's last turn ended, read from the Chat Completions fields.
// `result.reason === 'done'` only says why the loop stopped (no tool calls
// left to run); a truncated or refused answer stops the loop the same way.
function finishOf(response: OpenAI.ChatCompletion | undefined): Finish {
  const choice = response?.choices[0];
  if (choice === undefined) {
    return { kind: 'other', detail: 'no choices' };
  }
  // A refusal arrives as finish_reason 'stop' with message.refusal set, so
  // check it before the finish reason.
  if (choice.message.refusal) {
    return { kind: 'refused', detail: choice.message.refusal };
  }
  switch (choice.finish_reason) {
    case 'stop':
      return { kind: 'finished' };
    case 'length':
      return { kind: 'cut_off', detail: choice.finish_reason };
    case 'content_filter':
      return { kind: 'refused', detail: choice.finish_reason };
    default:
      return { kind: 'other', detail: choice.finish_reason };
  }
}

async function main() {
  const client = new OpenAI();

  const result = await runAgent({
    binding: openaiBinding,
    callModel: (messages) =>
      client.chat.completions.create({
        model: 'gpt-4o',
        tools: toOpenAITools([weather]),
        messages,
      }),
    tools: [weather],
    initialMessages: [{ role: 'user', content: 'What is the weather in San Francisco?' }],
  });

  console.log('reason:', result.reason);
  console.log('turns:', result.turns);

  const finish = finishOf(result.lastResponse);
  switch (finish.kind) {
    case 'finished':
      console.log('final text:', result.lastResponse?.choices[0]?.message.content);
      break;
    case 'cut_off':
      console.warn(`the answer was cut off (${finish.detail}); raise the token limit or continue`);
      break;
    case 'refused':
      console.warn(`the model declined or the answer was filtered (${finish.detail})`);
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
