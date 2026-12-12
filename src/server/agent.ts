import crypto from 'node:crypto';
import { GoogleGenAI, type Content, type GenerateContentResponse, type Part } from '@google/genai';
import {
  GEMINI_TOOL_DECLARATIONS,
  isValidToolName,
  TOOL_REPO,
  type ToolName,
} from './tools.ts';

export const SYSTEM_PROMPT =
  "Use tools only when needed. Once the results sufficiently answer the question, respond. Do not repeatedly search for the same information. If a tool fails, use information already retrieved when sufficient. Make at most 3 tool calls per user question. If evidence remains incomplete, explain the limitation. Don't answer any question on your own use external tools if information is asked";

export const DEFAULT_GEMINI_MODEL = 'gemini-3.5-flash-lite';
export const MAX_TOOL_CALLS_PER_QUERY = 3;
const MAX_LOOP_ITERATIONS = 5;
const MAX_CHAT_HISTORY_MESSAGES = 60;
const MAX_TRANSIENT_RETRIES = 2;

export interface SimpleHistoryMessage {
  role: 'user' | 'assistant';
  content: string;
}

export interface ToolTraceEntry {
  step: number;
  toolCallId: string;
  tool: string;
  arguments: Record<string, unknown>;
  output: string;
  status: 'success' | 'fallback' | 'skipped_limit';
  durationMs: number;
}

export interface ConversationTurn {
  id: string;
  timestamp: string;
  query: string;
  answer: string;
  model: string;
  toolCallsUsed: number;
  durationMs: number;
  trace: ToolTraceEntry[];
}

export interface AgentQueryResult {
  model: string;
  query: string;
  answer: string;
  toolCallsUsed: number;
  maxToolCalls: number;
  durationMs: number;
  trace: ToolTraceEntry[];
  historyLength: number;
  chat_history: SimpleHistoryMessage[];
  timestamp: string;
}

// In-memory chat history mirroring the Python `chat_history = []` loop
let chatHistory: Content[] = [];
let simpleHistory: SimpleHistoryMessage[] = [];
let recordedTurns: ConversationTurn[] = [];

export function getHistorySnapshot(): {
  historyLength: number;
  chat_history: SimpleHistoryMessage[];
  turns: ConversationTurn[];
} {
  return {
    historyLength: chatHistory.length,
    chat_history: simpleHistory,
    turns: recordedTurns,
  };
}

export function clearHistory(): void {
  chatHistory = [];
  simpleHistory = [];
  recordedTurns = [];
}

function resolveApiKey(): string {
  return (process.env.GEMINI_API_KEY ?? process.env.GOOGLE_API_KEY ?? '').trim();
}

export function getGeminiConfig(): {
  apiKeyConfigured: boolean;
  model: string;
  envVarName: string;
} {
  const rawKey = resolveApiKey();
  const apiKeyConfigured =
    rawKey.length > 0 &&
    rawKey !== 'YOUR_GEMINI_API_KEY' &&
    rawKey !== 'MY_GEMINI_API_KEY';

  const model = process.env.GEMINI_MODEL?.trim() || DEFAULT_GEMINI_MODEL;

  return {
    apiKeyConfigured,
    model,
    envVarName: 'GEMINI_API_KEY',
  };
}

export class MissingApiKeyError extends Error {
  constructor() {
    super(
      'GEMINI_API_KEY is not set in the server environment. Configure GEMINI_API_KEY in AI Studio Settings -> Secrets, Vercel Environment Variables, or your .env file.'
    );
    this.name = 'MissingApiKeyError';
  }
}

function createGeminiClient(apiKey: string): GoogleGenAI {
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

function extractToolQuery(args: Record<string, unknown> | undefined): {
  query: string;
  parsed: Record<string, unknown>;
} {
  if (args && typeof args === 'object' && !Array.isArray(args)) {
    const queryVal =
      typeof args.query === 'string'
        ? args.query
        : typeof args.__arg1 === 'string'
          ? args.__arg1
          : JSON.stringify(args);
    return { query: queryVal, parsed: args };
  }
  return { query: '', parsed: {} };
}

function isRetryableError(err: unknown): boolean {
  if (!err || typeof err !== 'object') return false;
  const status = 'status' in err && typeof err.status === 'number' ? err.status : undefined;
  return status === 500 || status === 503 || status === 504;
}

async function generateWithRetry(
  ai: GoogleGenAI,
  request: Parameters<GoogleGenAI['models']['generateContent']>[0]
): Promise<GenerateContentResponse> {
  let lastError: unknown;
  for (let attempt = 0; attempt <= MAX_TRANSIENT_RETRIES; attempt++) {
    try {
      return await ai.models.generateContent(request);
    } catch (err) {
      lastError = err;
      if (attempt < MAX_TRANSIENT_RETRIES && isRetryableError(err)) {
        const delayMs = 350 * 2 ** attempt;
        await new Promise((resolve) => setTimeout(resolve, delayMs));
        continue;
      }
      throw err;
    }
  }
  throw lastError;
}

function toGeminiContents(history: Array<{ role: 'user' | 'assistant' | 'model'; content: string }>): Content[] {
  return history.slice(-MAX_CHAT_HISTORY_MESSAGES).map((m) => ({
    role: m.role === 'user' ? 'user' : 'model',
    parts: [{ text: m.content }],
  }));
}

export async function runAgentQuery(params: {
  query: string;
  resetHistory?: boolean;
  model?: string;
  clientHistory?: Array<{ role: 'user' | 'assistant' | 'model'; content: string }>;
}): Promise<AgentQueryResult> {
  const config = getGeminiConfig();
  if (!config.apiKeyConfigured) {
    throw new MissingApiKeyError();
  }

  const activeModel = params.model?.trim() || config.model;
  const startedAt = Date.now();

  if (params.resetHistory) {
    clearHistory();
  }

  const usingClientHistory = Array.isArray(params.clientHistory);
  const baseContents: Content[] = usingClientHistory
    ? toGeminiContents(params.clientHistory!)
    : chatHistory;

  const ai = createGeminiClient(resolveApiKey());
  const internalContents: Content[] = [];
  const trace: ToolTraceEntry[] = [];
  let toolCallsUsed = 0;
  let finalAnswer = '';

  for (let iteration = 0; iteration < MAX_LOOP_ITERATIONS; iteration++) {
    const remainingBudget = MAX_TOOL_CALLS_PER_QUERY - toolCallsUsed;
    const allowTools = remainingBudget > 0 && iteration < MAX_LOOP_ITERATIONS - 1;

    const contents: Content[] = [
      ...baseContents,
      { role: 'user', parts: [{ text: params.query }] },
      ...internalContents,
    ];

    const response = await generateWithRetry(ai, {
      model: activeModel,
      contents,
      config: {
        systemInstruction: SYSTEM_PROMPT,
        ...(allowTools
          ? { tools: [{ functionDeclarations: GEMINI_TOOL_DECLARATIONS }] }
          : {}),
      },
    });

    const candidateContent = response.candidates?.[0]?.content;
    const functionCalls = response.functionCalls ?? [];

    if (functionCalls.length === 0) {
      finalAnswer = (response.text ?? '').trim();
      if (candidateContent) {
        internalContents.push(candidateContent);
      } else if (finalAnswer) {
        internalContents.push({ role: 'model', parts: [{ text: finalAnswer }] });
      }
      break;
    }

    // Preserve candidate content verbatim (including thoughtSignature & functionCall parts)
    if (candidateContent) {
      internalContents.push(candidateContent);
    } else {
      internalContents.push({
        role: 'model',
        parts: functionCalls.map((fc) => ({ functionCall: fc })),
      });
    }

    const functionResponseParts: Part[] = [];

    for (const fc of functionCalls) {
      const toolName = fc.name ?? '';
      const toolCallId = fc.id ?? crypto.randomUUID();
      const { query: toolQuery, parsed: parsedArgs } = extractToolQuery(fc.args);
      const stepIndex = trace.length + 1;

      if (toolCallsUsed >= MAX_TOOL_CALLS_PER_QUERY) {
        const limitMsg =
          'Tool call limit (3 per user question) reached. Synthesize the best answer using the information already retrieved, and explain any remaining limitation.';
        trace.push({
          step: stepIndex,
          toolCallId,
          tool: toolName,
          arguments: parsedArgs,
          output: limitMsg,
          status: 'skipped_limit',
          durationMs: 0,
        });
        functionResponseParts.push({
          functionResponse: {
            ...(fc.id ? { id: fc.id } : {}),
            name: toolName,
            response: { output: limitMsg },
          },
        });
        continue;
      }

      toolCallsUsed += 1;
      const toolStart = Date.now();
      let toolOutput = 'No output found';
      let status: 'success' | 'fallback' = 'success';

      try {
        if (!isValidToolName(toolName)) {
          throw new Error(`Unknown tool: ${toolName}`);
        }
        const executor = TOOL_REPO[toolName as ToolName];
        const rawResult = await executor(toolQuery);
        toolOutput = rawResult && rawResult.trim().length > 0 ? rawResult : 'No output found';
        if (toolOutput === 'No output found') {
          status = 'fallback';
        }
      } catch {
        toolOutput = 'No output found';
        status = 'fallback';
      }

      const toolDurationMs = Date.now() - toolStart;
      trace.push({
        step: stepIndex,
        toolCallId,
        tool: toolName,
        arguments: parsedArgs,
        output: toolOutput,
        status,
        durationMs: toolDurationMs,
      });

      functionResponseParts.push({
        functionResponse: {
          ...(fc.id ? { id: fc.id } : {}),
          name: toolName,
          response: { output: toolOutput },
        },
      });
    }

    internalContents.push({
      role: 'user',
      parts: functionResponseParts,
    });
  }

  if (!finalAnswer) {
    finalAnswer =
      'I reached the maximum tool-calling steps without producing a final synthesis. Please refine your query or retry.';
  }

  const durationMs = Date.now() - startedAt;
  const timestamp = new Date().toISOString();

  const normalizedClientHistory: SimpleHistoryMessage[] = usingClientHistory
    ? params.clientHistory!.map((m) => ({
        role: m.role === 'user' ? ('user' as const) : ('assistant' as const),
        content: m.content,
      }))
    : simpleHistory;

  const updatedSimpleHistory: SimpleHistoryMessage[] = [
    ...normalizedClientHistory,
    { role: 'user' as const, content: params.query },
    { role: 'assistant' as const, content: finalAnswer },
  ].slice(-MAX_CHAT_HISTORY_MESSAGES);

  if (!usingClientHistory) {
    chatHistory.push({ role: 'user', parts: [{ text: params.query }] });
    chatHistory.push(...internalContents);
    if (chatHistory.length > MAX_CHAT_HISTORY_MESSAGES) {
      chatHistory = chatHistory.slice(-MAX_CHAT_HISTORY_MESSAGES);
    }
    simpleHistory = updatedSimpleHistory;
  }

  recordedTurns.push({
    id: crypto.randomUUID(),
    timestamp,
    query: params.query,
    answer: finalAnswer,
    model: activeModel,
    toolCallsUsed,
    durationMs,
    trace,
  });
  if (recordedTurns.length > 30) {
    recordedTurns = recordedTurns.slice(-30);
  }

  return {
    model: activeModel,
    query: params.query,
    answer: finalAnswer,
    toolCallsUsed,
    maxToolCalls: MAX_TOOL_CALLS_PER_QUERY,
    durationMs,
    trace,
    historyLength: usingClientHistory ? updatedSimpleHistory.length : chatHistory.length,
    chat_history: updatedSimpleHistory,
    timestamp,
  };
}
