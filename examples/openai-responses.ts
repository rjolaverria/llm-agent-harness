// Live smoke example for the OpenAI Responses API binding. Same weather-tool
// scenario as examples/openai.ts, but the transcript is native Responses
// input items (reasoning, messages, function_call and function_call_output)
// instead of Chat Completions messages. Imports from ../src (not the package
// name) so `npx tsx examples/openai-responses.ts` works from a clone without
// a build step first — see examples/README.md.
//
// Requires: OPENAI_API_KEY
// Run: npx tsx examples/openai-responses.ts
import OpenAI from 'openai';
import { z } from 'zod';
import { outcomeOf, runAgent, tool } from '../src/index.js';
import { openaiResponsesBinding, toOpenAIResponsesTools } from '../src/openai-responses.js';

const weatherSchema = z.object({ location: z.string() });
const weather = tool({
  name: 'get_weather',
  description: 'Get the current weather for a location.',
  schema: weatherSchema,
  jsonSchema: z.toJSONSchema(weatherSchema),
  execute: ({ location }) => `The weather in ${location} is sunny and 72°F.`,
});

async function main() {
  const client = new OpenAI();

  const result = await runAgent({
    binding: openaiResponsesBinding,
    callModel: (input) =>
      client.responses.create({
        model: 'gpt-5-mini',
        tools: toOpenAIResponsesTools([weather]),
        input,
        // The binding replays reasoning items between turns. With store: false
        // the API can't look them up by id, so ask for their encrypted content.
        store: false,
        include: ['reasoning.encrypted_content'],
      }),
    tools: [weather],
    initialMessages: [{ role: 'user', content: 'What is the weather in San Francisco?' }],
  });

  console.log('reason:', result.reason);
  console.log(
    'outcome:',
    result.lastResponse && outcomeOf(openaiResponsesBinding, result.lastResponse),
  );
  console.log('turns:', result.turns);
  console.log('final text:', result.lastResponse?.output_text);

  // A smoke test that never calls the tool proves nothing about the tool
  // loop — fail loudly instead of exiting 0 on a no-op run.
  if (result.reason !== 'done' || result.toolCallsMade === 0) {
    throw new Error(
      `expected the loop to finish 'done' having made at least one tool call, got reason=${result.reason} toolCallsMade=${result.toolCallsMade}`,
    );
  }
}

main().catch((error: unknown) => {
  console.error(error);
  process.exit(1);
});
