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
import { runAgent, tool } from '../src/index.js';
import { openaiResponsesBinding, toOpenAIResponsesTools } from '../src/openai-responses.js';

const weatherSchema = z.object({ location: z.string() });
// Counted in execute itself: toolCallsMade also counts requests that were
// blocked, invalid or never run, so it can't show that the tool ran.
let weatherRuns = 0;
const weather = tool({
  name: 'get_weather',
  description: 'Get the current weather for a location.',
  schema: weatherSchema,
  jsonSchema: z.toJSONSchema(weatherSchema),
  execute: ({ location }) => {
    weatherRuns += 1;
    return `The weather in ${location} is sunny and 72°F.`;
  },
});

type Finish =
  | { kind: 'finished' }
  | { kind: 'cut_off'; detail: string }
  | { kind: 'refused'; detail: string }
  | { kind: 'other'; detail: string };

// How the model's last turn ended, read from the Responses API's own fields.
// `result.reason === 'done'` only says why the loop stopped (no tool calls
// left to run); a truncated or refused answer stops the loop the same way.
function finishOf(response: OpenAI.Responses.Response | undefined): Finish {
  if (response?.status === 'incomplete') {
    const reason = response.incomplete_details?.reason;
    return reason === 'content_filter'
      ? { kind: 'refused', detail: reason }
      : { kind: 'cut_off', detail: reason ?? 'incomplete' };
  }
  if (response?.status !== 'completed') {
    return { kind: 'other', detail: String(response?.status) };
  }
  // A refusal arrives in a completed response, as a refusal content part.
  for (const item of response.output) {
    if (item.type === 'message') {
      const refusal = item.content.find((part) => part.type === 'refusal');
      if (refusal !== undefined) {
        return { kind: 'refused', detail: refusal.refusal };
      }
    }
  }
  return { kind: 'finished' };
}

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
  console.log('turns:', result.turns);
  console.log('weather tool runs:', weatherRuns);

  const finish = finishOf(result.lastResponse);
  const finalText = result.lastResponse?.output_text ?? '';
  switch (finish.kind) {
    case 'finished':
      console.log('final text:', finalText);
      break;
    case 'cut_off':
      console.warn(
        `the answer was cut off (${finish.detail}); raise max_output_tokens or continue`,
      );
      break;
    case 'refused':
      console.warn(`the model declined or the answer was filtered (${finish.detail})`);
      break;
    case 'other':
      console.warn(`the model stopped for another reason (${finish.detail})`);
      break;
  }

  // A smoke test that never runs the tool proves nothing about the tool loop,
  // and 'done' alone can still mean the final answer was cut off or refused.
  // Fail loudly unless the tool really ran and the last response completed
  // with a non-empty answer and no refusal.
  if (weatherRuns === 0) {
    throw new Error(`expected get_weather to run at least once, got reason=${result.reason}`);
  }
  if (result.reason !== 'done' || finish.kind !== 'finished' || finalText.trim() === '') {
    throw new Error(
      `expected a completed final answer, got reason=${result.reason} finish=${finish.kind}`,
    );
  }
}

main().catch((error: unknown) => {
  console.error(error);
  process.exit(1);
});
