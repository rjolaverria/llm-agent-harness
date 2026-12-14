// Live smoke example for the Gemini binding. Same weather-tool scenario as
// examples/anthropic.ts. Imports from ../src (not the package name) so
// `npx tsx examples/gemini.ts` works from a clone without a build step
// first — see examples/README.md.
//
// The Gemini binding synthesizes a toolCallId when functionCall.id is absent
// and echoes that same id back in functionResponse.id (see src/gemini.ts).
// This has not been exercised against the live API — running this example
// with a real GEMINI_API_KEY is the empirical check for whether Gemini
// accepts a synthesized functionResponse.id it never issued itself.
//
// Requires: GEMINI_API_KEY (or GOOGLE_API_KEY)
// Run: npx tsx examples/gemini.ts
import { GoogleGenAI, type GenerateContentResponse } from '@google/genai';
import { z } from 'zod';
import { runAgent, tool } from '../src/index.js';
import { geminiBinding, toGeminiTools } from '../src/gemini.js';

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

/** Finish reasons that mean Gemini blocked or filtered the answer. */
const BLOCKED_FINISH_REASONS: ReadonlySet<string> = new Set([
  'SAFETY',
  'RECITATION',
  'BLOCKLIST',
  'PROHIBITED_CONTENT',
  'SPII',
  'IMAGE_SAFETY',
  'IMAGE_PROHIBITED_CONTENT',
]);

// How the model's last turn ended, read from Gemini's own fields.
// `result.reason === 'done'` only says why the loop stopped (no tool calls
// left to run); a truncated or blocked answer stops the loop the same way.
function finishOf(response: GenerateContentResponse | undefined): Finish {
  const candidate = response?.candidates?.[0];
  if (candidate === undefined) {
    // A blocked prompt comes back with no candidates, only a block reason.
    const blockReason: string | undefined = response?.promptFeedback?.blockReason;
    return blockReason !== undefined
      ? { kind: 'refused', detail: `prompt blocked: ${blockReason}` }
      : { kind: 'other', detail: 'no candidates' };
  }
  const finishReason: string | undefined = candidate.finishReason;
  if (finishReason === 'STOP') {
    return { kind: 'finished' };
  }
  if (finishReason === 'MAX_TOKENS') {
    return { kind: 'cut_off', detail: finishReason };
  }
  if (finishReason !== undefined && BLOCKED_FINISH_REASONS.has(finishReason)) {
    return { kind: 'refused', detail: finishReason };
  }
  return { kind: 'other', detail: String(finishReason) };
}

async function main() {
  // The no-arg `new GoogleGenAI()` form only console.warns when no API key is
  // configured and can silently fall through to ambient Google auth (e.g. a
  // gcloud ADC credential) instead of failing — read and check the key
  // ourselves so a missing key fails loudly instead of routing somewhere
  // unexpected. Take the first non-empty (trimmed) of the two vars: an
  // empty-string GEMINI_API_KEY would pass a plain `?? ` check yet still be
  // unusable, and would incorrectly block falling back to GOOGLE_API_KEY.
  const apiKey = [process.env.GEMINI_API_KEY, process.env.GOOGLE_API_KEY]
    .map((v) => v?.trim())
    .find((v) => v !== undefined && v !== '');
  if (apiKey === undefined) {
    throw new Error('GEMINI_API_KEY (or GOOGLE_API_KEY) must be set to run this example.');
  }
  const client = new GoogleGenAI({ apiKey });

  const result = await runAgent({
    binding: geminiBinding,
    callModel: (messages) =>
      client.models.generateContent({
        model: 'gemini-2.0-flash',
        config: { tools: toGeminiTools([weather]) },
        contents: messages,
      }),
    tools: [weather],
    initialMessages: [{ role: 'user', parts: [{ text: 'What is the weather in San Francisco?' }] }],
  });

  console.log('reason:', result.reason);
  console.log('turns:', result.turns);

  const finish = finishOf(result.lastResponse);
  switch (finish.kind) {
    case 'finished':
      console.log('final text:', result.lastResponse?.text);
      break;
    case 'cut_off':
      console.warn(`the answer was cut off (${finish.detail}); raise maxOutputTokens or continue`);
      break;
    case 'refused':
      console.warn(`the answer was blocked (${finish.detail})`);
      break;
    case 'other':
      console.warn(`the model stopped for another reason (${finish.detail})`);
      break;
  }

  // A smoke test that never calls the tool proves nothing about the tool
  // loop, and a cut-off or blocked answer is not a pass either — fail loudly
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
