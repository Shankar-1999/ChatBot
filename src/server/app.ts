import 'dotenv/config';
import express, { type Request, type Response } from 'express';
import { z } from 'zod';
import {
  clearHistory,
  DEFAULT_GEMINI_MODEL,
  getGeminiConfig,
  getHistorySnapshot,
  MAX_TOOL_CALLS_PER_QUERY,
  MissingApiKeyError,
  runAgentQuery,
  SYSTEM_PROMPT,
} from './agent.ts';
import { isValidToolName, TOOL_CATALOG, TOOL_REPO } from './tools.ts';

const historyItemSchema = z.object({
  role: z.enum(['user', 'assistant', 'model']),
  content: z.string().min(1).max(8000),
});

const queryRequestSchema = z
  .object({
    query: z.string().trim().min(1).max(4000).optional(),
    message: z.string().trim().min(1).max(4000).optional(),
    user_message: z.string().trim().min(1).max(4000).optional(),
    resetHistory: z.boolean().optional(),
    chat_history: z.array(historyItemSchema).max(40).optional(),
    model: z
      .string()
      .trim()
      .min(1)
      .max(64)
      .regex(/^[a-zA-Z0-9._-]+$/, 'Invalid model identifier')
      .optional(),
  })
  .refine((data) => Boolean(data.query || data.message || data.user_message), {
    message: 'Provide a non-empty "query" (or "message" / "user_message") string in the JSON body.',
  });

const toolRunSchema = z.object({
  tool: z.enum(['duckduckgo_search', 'wikipedia', 'arxiv', 'pubmed']),
  query: z
    .string()
    .trim()
    .min(1, 'Tool query cannot be empty')
    .max(500, 'Tool query must be 500 characters or fewer'),
});

function extractSafeError(err: unknown): { status: number; code: string; message: string } {
  if (err instanceof MissingApiKeyError) {
    return {
      status: 503,
      code: 'MISSING_API_KEY',
      message: err.message,
    };
  }

  if (err && typeof err === 'object') {
    const maybeStatus = 'status' in err && typeof err.status === 'number' ? err.status : undefined;
    const maybeMessage = 'message' in err && typeof err.message === 'string' ? err.message : '';

    if (
      maybeStatus === 401 ||
      maybeStatus === 403 ||
      /API_KEY_INVALID|PERMISSION_DENIED/i.test(maybeMessage)
    ) {
      return {
        status: maybeStatus === 403 ? 403 : 401,
        code: 'INVALID_API_KEY',
        message:
          'Google Gemini rejected GEMINI_API_KEY. Check or select your API key in Settings -> Secrets or environment variables.',
      };
    }
    if (maybeStatus === 429 || /RESOURCE_EXHAUSTED/i.test(maybeMessage)) {
      return {
        status: 429,
        code: 'RATE_LIMITED',
        message:
          'Google Gemini API rate limit or quota exceeded (429). Check your quota or billing tier in Settings -> Secrets.',
      };
    }
    if (maybeStatus === 404 || /NOT_FOUND/i.test(maybeMessage)) {
      return {
        status: 404,
        code: 'MODEL_NOT_FOUND',
        message: maybeMessage.slice(0, 300) || 'Requested Google Gemini model was not found.',
      };
    }
    if (maybeStatus && maybeStatus >= 400 && maybeStatus < 500) {
      return {
        status: maybeStatus,
        code: 'UPSTREAM_BAD_REQUEST',
        message: maybeMessage.slice(0, 300) || 'Upstream Google Gemini request was rejected.',
      };
    }
  }

  return {
    status: 500,
    code: 'INTERNAL_ERROR',
    message: 'An unexpected error occurred while processing the query.',
  };
}

function buildOpenApiSpec() {
  const cfg = getGeminiConfig();
  return {
    openapi: '3.0.3',
    info: {
      title: 'ToolLoop Research API',
      version: '1.0.0',
      description:
        'Bounded multi-tool research chat API backed by Google Gemini (gemini-3.5-flash-lite) with DuckDuckGo Search, Wikipedia, ArXiv, and PubMed tools (max 3 tool calls per user question).',
    },
    paths: {
      '/api/chat': {
        post: {
          summary: 'Send a chat query to the research agent',
          description:
            'Runs the bounded tool-calling loop using GEMINI_API_KEY from environment variables. Pass optional chat_history for stateless multi-turn continuity on serverless hosts like Vercel.',
          requestBody: {
            required: true,
            content: {
              'application/json': {
                schema: {
                  type: 'object',
                  properties: {
                    query: {
                      type: 'string',
                      description: 'The user question (also accepts "message" or "user_message").',
                      example: 'What are the key findings of Attention Is All You Need on ArXiv?',
                    },
                    chat_history: {
                      type: 'array',
                      description:
                        'Optional prior conversation turns ([{ role: "user"|"assistant", content: "..." }]) for stateless serverless multi-turn chats.',
                      items: {
                        type: 'object',
                        properties: {
                          role: { type: 'string', enum: ['user', 'assistant', 'model'] },
                          content: { type: 'string' },
                        },
                      },
                    },
                    resetHistory: {
                      type: 'boolean',
                      description: 'Optional. Set true to clear in-memory chat_history before this turn.',
                      default: false,
                    },
                    model: {
                      type: 'string',
                      description: `Optional Google Gemini model override (default: ${cfg.model}).`,
                      example: DEFAULT_GEMINI_MODEL,
                    },
                  },
                },
              },
            },
          },
          responses: {
            '200': { description: 'Successful agent response with tool trace and updated chat_history' },
            '400': { description: 'Validation error' },
            '401': { description: 'Invalid GEMINI_API_KEY' },
            '404': { description: 'Configured model not found or unsupported' },
            '503': { description: 'GEMINI_API_KEY missing in environment variables' },
          },
        },
      },
      '/api/query': {
        post: {
          summary: 'Send a chat query (alias of /api/chat)',
        },
      },
      '/api/history': {
        get: { summary: 'Get current in-memory chat_history turns' },
        delete: { summary: 'Clear in-memory chat_history' },
      },
      '/api/tools/run': {
        post: {
          summary: 'Run a single research tool directly (duckduckgo_search, wikipedia, arxiv, pubmed)',
        },
      },
      '/api/health': {
        get: { summary: 'Health and configuration readiness check' },
      },
    },
  };
}

const DOCS_HTML = `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>ToolLoop Research API Docs</title>
  <style>
    :root { color-scheme: light; }
    body { font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; color: #0f172a; background: #f8fafc; margin: 0; line-height: 1.6; }
    main { max-width: 880px; margin: 0 auto; padding: 40px 24px 72px; }
    h1 { font-size: 1.75rem; margin: 0 0 8px; letter-spacing: -0.02em; }
    h2 { font-size: 1.125rem; margin: 36px 0 12px; padding-top: 24px; border-top: 1px solid #e2e8f0; }
    h3 { font-size: 0.95rem; margin: 20px 0 8px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
    p { color: #334155; margin: 0 0 12px; font-size: 0.9375rem; }
    code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.85em; background: #e2e8f0; padding: 2px 6px; border-radius: 4px; }
    pre { background: #0f172a; color: #f8fafc; padding: 16px; border-radius: 8px; overflow-x: auto; font-size: 0.825rem; line-height: 1.55; margin: 12px 0; }
    pre code { background: none; padding: 0; color: inherit; }
    table { width: 100%; border-collapse: collapse; background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; overflow: hidden; font-size: 0.875rem; }
    th, td { text-align: left; padding: 10px 14px; border-bottom: 1px solid #e2e8f0; }
    th { background: #f1f5f9; font-weight: 600; color: #475569; font-size: 0.8rem; }
    tr:last-child td { border-bottom: none; }
    .method { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-weight: 600; }
    .post { color: #1d4ed8; }
    .get { color: #15803d; }
    .del { color: #b91c1c; }
    a { color: #2563eb; text-decoration: none; }
    a:hover { text-decoration: underline; }
    .meta { font-size: 0.85rem; color: #475569; margin-bottom: 24px; }
  </style>
</head>
<body>
  <main>
    <h1>ToolLoop Research API Documentation</h1>
    <p class="meta">
      Bounded multi-tool chat API using Google Gemini (<code>gemini-3.5-flash-lite</code>) &middot;
      Tools: <code>duckduckgo_search</code>, <code>wikipedia</code>, <code>arxiv</code>, <code>pubmed</code> &middot;
      <a href="/openapi.json">OpenAPI JSON Spec</a>
    </p>

    <h2>Endpoints</h2>
    <table>
      <thead>
        <tr><th>Method</th><th>Path</th><th>Description</th></tr>
      </thead>
      <tbody>
        <tr><td class="method post">POST</td><td><code>/api/chat</code></td><td>Send a chat query through the bounded tool-calling loop (max 3 tool calls).</td></tr>
        <tr><td class="method post">POST</td><td><code>/api/query</code></td><td>Alias of <code>POST /api/chat</code>.</td></tr>
        <tr><td class="method get">GET</td><td><code>/api/history</code></td><td>Retrieve recorded in-memory <code>chat_history</code> and tool traces.</td></tr>
        <tr><td class="method del">DELETE</td><td><code>/api/history</code></td><td>Clear in-memory <code>chat_history</code>.</td></tr>
        <tr><td class="method post">POST</td><td><code>/api/tools/run</code></td><td>Directly test one tool (<code>duckduckgo_search</code>, <code>wikipedia</code>, <code>arxiv</code>, <code>pubmed</code>).</td></tr>
        <tr><td class="method get">GET</td><td><code>/api/health</code></td><td>Check server status, active Gemini model, and whether <code>GEMINI_API_KEY</code> is configured.</td></tr>
        <tr><td class="method get">GET</td><td><code>/openapi.json</code></td><td>Machine-readable OpenAPI 3.0 specification.</td></tr>
      </tbody>
    </table>

    <h2>POST /api/chat</h2>
    <p>Accepts <code>query</code> (or <code>message</code> / <code>user_message</code>), optional <code>chat_history</code> (recommended for multi-turn chats on Vercel serverless), optional <code>resetHistory</code>, and optional <code>model</code>.</p>

    <h3>Python Example</h3>
    <pre><code id="py-example">import requests

API_URL = "/api/chat"
chat_history = []

while True:
    user_message = input("Please enter your message: ").strip()
    if user_message.lower() in ("exit", "stop", "break"):
        break

    res = requests.post(
        API_URL,
        json={"query": user_message, "chat_history": chat_history},
        timeout=60,
    )
    res.raise_for_status()
    data = res.json()
    chat_history = data["chat_history"]
    print(data["answer"])</code></pre>

    <h3>cURL Example</h3>
    <pre><code id="curl-example">curl -X POST "/api/chat" \\
  -H "Content-Type: application/json" \\
  -d '{"query": "What is CRISPR according to Wikipedia?"}'</code></pre>
  </main>
  <script>
    (function () {
      var origin = window.location.origin;
      var ids = ['curl-example', 'py-example'];
      for (var i = 0; i < ids.length; i++) {
        var el = document.getElementById(ids[i]);
        if (el) {
          el.textContent = el.textContent.replace('"/api/', '"' + origin + '/api/');
        }
      }
    })();
  </script>
</body>
</html>`;

export const app = express();
app.disable('x-powered-by');
app.use(express.json({ limit: '64kb' }));

function apiInfoPayload() {
  const cfg = getGeminiConfig();
  return {
    name: 'ToolLoop Research API',
    status: 'ok',
    provider: 'google-gemini',
    apiKeyConfigured: cfg.apiKeyConfigured,
    envVarName: cfg.envVarName,
    model: cfg.model,
    maxToolCalls: MAX_TOOL_CALLS_PER_QUERY,
    tools: TOOL_CATALOG.map((t) => t.name),
    docs: '/docs',
    openapi: '/openapi.json',
    endpoints: {
      chat: {
        method: 'POST',
        path: '/api/chat',
        body: {
          query: 'string (required)',
          chat_history: '[{ role: "user"|"assistant", content: string }] (optional)',
          resetHistory: 'boolean (optional)',
          model: 'string (optional)',
        },
      },
      query: { method: 'POST', path: '/api/query' },
      history: { method: 'GET', path: '/api/history' },
      clearHistory: { method: 'DELETE', path: '/api/history' },
      runTool: {
        method: 'POST',
        path: '/api/tools/run',
        body: { tool: 'duckduckgo_search | wikipedia | arxiv | pubmed', query: 'string' },
      },
      health: { method: 'GET', path: '/api/health' },
    },
  };
}

async function handleChatQuery(req: Request, res: Response) {
  const parsed = queryRequestSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({
      code: 'VALIDATION_ERROR',
      error: parsed.error.issues[0]?.message || 'Invalid request payload',
    });
    return;
  }

  const queryText = (parsed.data.query ?? parsed.data.message ?? parsed.data.user_message ?? '').trim();

  try {
    const result = await runAgentQuery({
      query: queryText,
      resetHistory: parsed.data.resetHistory,
      model: parsed.data.model,
      clientHistory: parsed.data.chat_history,
    });
    res.json(result);
  } catch (err) {
    const safe = extractSafeError(err);
    res.status(safe.status).json({
      code: safe.code,
      error: safe.message,
    });
  }
}

app.get('/', (_req, res) => {
  res.json(apiInfoPayload());
});

app.get('/docs', (_req, res) => {
  res.type('html').send(DOCS_HTML);
});

app.get('/openapi.json', (_req, res) => {
  res.json(buildOpenApiSpec());
});

app.get('/api/health', (_req, res) => {
  res.json(apiInfoPayload());
});

app.get('/api/config', (_req, res) => {
  const cfg = getGeminiConfig();
  res.json({
    provider: 'google-gemini',
    apiKeyConfigured: cfg.apiKeyConfigured,
    envVarName: cfg.envVarName,
    model: cfg.model,
    maxToolCalls: MAX_TOOL_CALLS_PER_QUERY,
    systemPrompt: SYSTEM_PROMPT,
    tools: TOOL_CATALOG,
  });
});

app.post('/api/chat', handleChatQuery);
app.post('/api/query', handleChatQuery);

app.get('/api/history', (_req, res) => {
  res.json(getHistorySnapshot());
});

app.delete('/api/history', (_req, res) => {
  clearHistory();
  res.json({ cleared: true });
});

app.post('/api/tools/run', async (req, res) => {
  const parsed = toolRunSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({
      code: 'VALIDATION_ERROR',
      error: parsed.error.issues[0]?.message || 'Invalid tool request',
    });
    return;
  }

  const { tool, query } = parsed.data;
  if (!isValidToolName(tool)) {
    res.status(400).json({ code: 'UNKNOWN_TOOL', error: 'Unsupported tool name' });
    return;
  }

  const startedAt = Date.now();
  try {
    const output = await TOOL_REPO[tool](query);
    res.json({
      tool,
      query,
      output,
      status: output === 'No output found' ? 'fallback' : 'success',
      durationMs: Date.now() - startedAt,
    });
  } catch {
    res.json({
      tool,
      query,
      output: 'No output found',
      status: 'fallback',
      durationMs: Date.now() - startedAt,
    });
  }
});

app.use((_req, res) => {
  res.status(404).json({
    code: 'NOT_FOUND',
    error: 'Route not found. Send POST /api/chat with {"query": "..."} or open GET /docs.',
  });
});

export default app;
