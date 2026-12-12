import { type FunctionDeclaration, Type } from '@google/genai';

export type ToolName = 'duckduckgo_search' | 'wikipedia' | 'arxiv' | 'pubmed';

export interface ToolMetadata {
  name: ToolName;
  label: string;
  source: string;
  description: string;
  exampleQuery: string;
}

export const TOOL_CATALOG: ToolMetadata[] = [
  {
    name: 'duckduckgo_search',
    label: 'DuckDuckGo Search',
    source: 'duckduckgo.com',
    description:
      'Search the live web for recent news, current facts, websites, and general information.',
    exampleQuery: 'latest Google Gemini release notes',
  },
  {
    name: 'wikipedia',
    label: 'Wikipedia',
    source: 'en.wikipedia.org',
    description:
      'Query Wikipedia articles for encyclopedic summaries, historical context, biographies, and established concepts.',
    exampleQuery: 'CRISPR gene editing',
  },
  {
    name: 'arxiv',
    label: 'ArXiv',
    source: 'export.arxiv.org',
    description:
      'Search scientific preprints in computer science, physics, mathematics, and quantitative biology on ArXiv.',
    exampleQuery: 'Attention Is All You Need transformer',
  },
  {
    name: 'pubmed',
    label: 'PubMed',
    source: 'ncbi.nlm.nih.gov',
    description:
      'Search peer-reviewed biomedical and clinical research abstracts indexed in NCBI PubMed.',
    exampleQuery: 'mRNA vaccine lipid nanoparticles clinical trial',
  },
];

export const GEMINI_TOOL_DECLARATIONS: FunctionDeclaration[] = [
  {
    name: 'duckduckgo_search',
    description:
      'A wrapper around DuckDuckGo Search. Useful for when you need to answer questions about current events or general web information. Input should be a search query.',
    parameters: {
      type: Type.OBJECT,
      properties: {
        query: {
          type: Type.STRING,
          description: 'The web search query to execute on DuckDuckGo.',
        },
      },
      required: ['query'],
    },
  },
  {
    name: 'wikipedia',
    description:
      'A wrapper around Wikipedia. Useful for when you need to answer general questions about people, places, companies, facts, historical events, or other subjects. Input should be a search query.',
    parameters: {
      type: Type.OBJECT,
      properties: {
        query: {
          type: Type.STRING,
          description: 'The topic or search term to look up on Wikipedia.',
        },
      },
      required: ['query'],
    },
  },
  {
    name: 'arxiv',
    description:
      'A wrapper around Arxiv.org. Useful for when you need to answer questions about Physics, Mathematics, Computer Science, Quantitative Biology, Quantitative Finance, Statistics, Electrical Engineering, and Economics from scientific articles on arxiv.org. Input should be a search query.',
    parameters: {
      type: Type.OBJECT,
      properties: {
        query: {
          type: Type.STRING,
          description: 'The scientific search query or paper title to search on ArXiv.',
        },
      },
      required: ['query'],
    },
  },
  {
    name: 'pubmed',
    description:
      'A wrapper around PubMed. Useful for when you need to answer questions about Medicine, Health, and Biological Topics from biomedical literature on PubMed. Input should be a search query.',
    parameters: {
      type: Type.OBJECT,
      properties: {
        query: {
          type: Type.STRING,
          description: 'The biomedical or clinical search query to run on PubMed.',
        },
      },
      required: ['query'],
    },
  },
];

const FETCH_TIMEOUT_MS = 10000;
const MAX_OUTPUT_CHARS = 4500;
const USER_AGENT = 'ToolLoopResearchAPI/1.0 (+https://example.local)';

function decodeHtmlEntities(input: string): string {
  return input
    .replace(/<!\[CDATA\[([\s\S]*?)\]\]>/g, '$1')
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&#x27;/g, "'")
    .replace(/&nbsp;/g, ' ')
    .replace(/&#(\d+);/g, (_m, code) => String.fromCharCode(Number(code)));
}

function stripHtmlTags(input: string): string {
  return decodeHtmlEntities(input.replace(/<[^>]+>/g, ' '))
    .replace(/\s+/g, ' ')
    .trim();
}

function truncateText(text: string, maxChars = MAX_OUTPUT_CHARS): string {
  const clean = text.trim();
  if (clean.length <= maxChars) return clean;
  return `${clean.slice(0, maxChars)}\n...[truncated]`;
}

async function fetchTextWithTimeout(url: string, init?: RequestInit): Promise<string> {
  const res = await fetch(url, {
    ...init,
    headers: {
      'User-Agent': USER_AGENT,
      Accept: 'text/html,application/xml,application/json;q=0.9,*/*;q=0.8',
      ...(init?.headers ?? {}),
    },
    signal: AbortSignal.timeout(FETCH_TIMEOUT_MS),
  });
  if (!res.ok) {
    throw new Error(`Upstream request failed with HTTP ${res.status}`);
  }
  return res.text();
}

async function fetchJsonWithTimeout<T>(url: string): Promise<T> {
  const res = await fetch(url, {
    headers: {
      'User-Agent': USER_AGENT,
      Accept: 'application/json',
    },
    signal: AbortSignal.timeout(FETCH_TIMEOUT_MS),
  });
  if (!res.ok) {
    throw new Error(`Upstream request failed with HTTP ${res.status}`);
  }
  return (await res.json()) as T;
}

export async function runDuckDuckGoSearch(query: string): Promise<string> {
  const cleanQuery = query.trim();
  if (!cleanQuery) return 'No output found';

  const results: string[] = [];

  try {
    const params = new URLSearchParams({ q: cleanQuery });
    const html = await fetchTextWithTimeout(`https://html.duckduckgo.com/html/?${params.toString()}`);

    const blockRegex = /<div[^>]*class="[^"]*result__body[^"]*"[^>]*>([\s\S]*?)<\/div>\s*<\/div>/gi;
    const titleRegex = /<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]*)"[^>]*>([\s\S]*?)<\/a>/i;
    const snippetRegex = /<a[^>]*class="[^"]*result__snippet[^"]*"[^>]*>([\s\S]*?)<\/a>|<div[^>]*class="[^"]*result__snippet[^"]*"[^>]*>([\s\S]*?)<\/div>/i;

    let match: RegExpExecArray | null;
    while ((match = blockRegex.exec(html)) !== null && results.length < 5) {
      const block = match[1];
      const titleMatch = titleRegex.exec(block);
      const snippetMatch = snippetRegex.exec(block);
      if (titleMatch) {
        const rawHref = decodeHtmlEntities(titleMatch[1]);
        const title = stripHtmlTags(titleMatch[2]);
        const snippet = snippetMatch ? stripHtmlTags(snippetMatch[1] || snippetMatch[2] || '') : '';
        let resolvedUrl = rawHref;
        const uddgMatch = rawHref.match(/[?&]uddg=([^&]+)/);
        if (uddgMatch) {
          try {
            resolvedUrl = decodeURIComponent(uddgMatch[1]);
          } catch {
            resolvedUrl = rawHref;
          }
        }
        if (title) {
          results.push(
            `${results.length + 1}. ${title}\n   Snippet: ${snippet || 'No snippet available.'}\n   URL: ${resolvedUrl}`
          );
        }
      }
    }
  } catch {
    // Fall back to DuckDuckGo Instant Answer API below
  }

  if (results.length === 0) {
    try {
      const iaParams = new URLSearchParams({
        q: cleanQuery,
        format: 'json',
        no_html: '1',
        skip_disambig: '1',
      });
      const ia = await fetchJsonWithTimeout<{
        Heading?: string;
        AbstractText?: string;
        AbstractURL?: string;
        Answer?: string;
        RelatedTopics?: Array<{
          Text?: string;
          FirstURL?: string;
          Topics?: Array<{ Text?: string; FirstURL?: string }>;
        }>;
      }>(`https://api.duckduckgo.com/?${iaParams.toString()}`);

      if (ia.Answer) {
        results.push(`Instant Answer: ${ia.Answer}`);
      }
      if (ia.AbstractText) {
        results.push(
          `${ia.Heading || cleanQuery}\n${ia.AbstractText}${ia.AbstractURL ? `\nSource: ${ia.AbstractURL}` : ''}`
        );
      }
      if (Array.isArray(ia.RelatedTopics)) {
        for (const item of ia.RelatedTopics) {
          if (results.length >= 5) break;
          if (item.Text) {
            results.push(`- ${item.Text}${item.FirstURL ? ` (${item.FirstURL})` : ''}`);
          } else if (Array.isArray(item.Topics)) {
            for (const sub of item.Topics) {
              if (results.length >= 5) break;
              if (sub.Text) {
                results.push(`- ${sub.Text}${sub.FirstURL ? ` (${sub.FirstURL})` : ''}`);
              }
            }
          }
        }
      }
    } catch {
      // Handled below
    }
  }

  if (results.length === 0) {
    return 'No output found';
  }
  return truncateText(results.join('\n\n'));
}

export async function runWikipediaQuery(query: string): Promise<string> {
  const cleanQuery = query.trim();
  if (!cleanQuery) return 'No output found';

  const searchParams = new URLSearchParams({
    action: 'query',
    list: 'search',
    srsearch: cleanQuery,
    srlimit: '3',
    format: 'json',
    utf8: '1',
  });

  const searchData = await fetchJsonWithTimeout<{
    query?: { search?: Array<{ pageid: number; title: string; snippet?: string }> };
  }>(`https://en.wikipedia.org/w/api.php?${searchParams.toString()}`);

  const matches = searchData.query?.search ?? [];
  if (matches.length === 0) {
    return 'No output found';
  }

  const pageIds = matches.map((m) => String(m.pageid)).join('|');
  const extractParams = new URLSearchParams({
    action: 'query',
    prop: 'extracts|info',
    inprop: 'url',
    exintro: '1',
    explaintext: '1',
    exchars: '1200',
    pageids: pageIds,
    format: 'json',
    utf8: '1',
  });

  const detailData = await fetchJsonWithTimeout<{
    query?: {
      pages?: Record<
        string,
        { pageid: number; title: string; extract?: string; fullurl?: string }
      >;
    };
  }>(`https://en.wikipedia.org/w/api.php?${extractParams.toString()}`);

  const pages = detailData.query?.pages ?? {};
  const formatted: string[] = [];

  for (const match of matches) {
    const page = pages[String(match.pageid)];
    if (!page) continue;
    const summary = (page.extract || stripHtmlTags(match.snippet || '')).trim();
    if (!summary) continue;
    formatted.push(
      `Page: ${page.title}\nURL: ${page.fullurl || `https://en.wikipedia.org/?curid=${page.pageid}`}\nSummary: ${summary}`
    );
  }

  if (formatted.length === 0) return 'No output found';
  return truncateText(formatted.join('\n\n'));
}

export async function runArxivQuery(query: string): Promise<string> {
  const cleanQuery = query.trim();
  if (!cleanQuery) return 'No output found';

  const params = new URLSearchParams({
    search_query: `all:${cleanQuery}`,
    start: '0',
    max_results: '3',
  });

  const xml = await fetchTextWithTimeout(`https://export.arxiv.org/api/query?${params.toString()}`);
  const entryRegex = /<entry>([\s\S]*?)<\/entry>/gi;
  const entries: string[] = [];

  let match: RegExpExecArray | null;
  while ((match = entryRegex.exec(xml)) !== null) {
    const block = match[1];
    const title = stripHtmlTags(block.match(/<title>([\s\S]*?)<\/title>/i)?.[1] ?? '');
    const published = stripHtmlTags(block.match(/<published>([\s\S]*?)<\/published>/i)?.[1] ?? '').slice(0, 10);
    const summary = stripHtmlTags(block.match(/<summary>([\s\S]*?)<\/summary>/i)?.[1] ?? '');
    const idUrl = stripHtmlTags(block.match(/<id>([\s\S]*?)<\/id>/i)?.[1] ?? '');

    const authorMatches = Array.from(block.matchAll(/<author>\s*<name>([\s\S]*?)<\/name>/gi)).map((m) =>
      stripHtmlTags(m[1])
    );

    if (title) {
      entries.push(
        `Published: ${published || 'Unknown'}\nTitle: ${title}\nAuthors: ${
          authorMatches.slice(0, 5).join(', ') || 'Unknown'
        }\nLink: ${idUrl}\nSummary: ${summary.slice(0, 900)}`
      );
    }
  }

  if (entries.length === 0) return 'No output found';
  return truncateText(entries.join('\n\n'));
}

export async function runPubmedQuery(query: string): Promise<string> {
  const cleanQuery = query.trim();
  if (!cleanQuery) return 'No output found';

  const searchParams = new URLSearchParams({
    db: 'pubmed',
    term: cleanQuery,
    retmax: '3',
    retmode: 'json',
    sort: 'relevance',
  });

  const searchData = await fetchJsonWithTimeout<{
    esearchresult?: { idlist?: string[] };
  }>(`https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?${searchParams.toString()}`);

  const ids = searchData.esearchresult?.idlist ?? [];
  if (ids.length === 0) return 'No output found';

  const fetchParams = new URLSearchParams({
    db: 'pubmed',
    id: ids.join(','),
    retmode: 'xml',
  });

  const xml = await fetchTextWithTimeout(
    `https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?${fetchParams.toString()}`
  );

  const articleRegex = /<PubmedArticle>([\s\S]*?)<\/PubmedArticle>/gi;
  const articles: string[] = [];

  let match: RegExpExecArray | null;
  while ((match = articleRegex.exec(xml)) !== null) {
    const block = match[1];
    const pmid = stripHtmlTags(block.match(/<PMID[^>]*>([\s\S]*?)<\/PMID>/i)?.[1] ?? '');
    const title = stripHtmlTags(block.match(/<ArticleTitle>([\s\S]*?)<\/ArticleTitle>/i)?.[1] ?? '');
    const journal = stripHtmlTags(block.match(/<Journal>[\s\S]*?<Title>([\s\S]*?)<\/Title>/i)?.[1] ?? '');
    const year =
      stripHtmlTags(block.match(/<PubDate>[\s\S]*?<Year>([\s\S]*?)<\/Year>/i)?.[1] ?? '') ||
      stripHtmlTags(block.match(/<PubDate>[\s\S]*?<MedlineDate>([\s\S]*?)<\/MedlineDate>/i)?.[1] ?? '');

    const abstractParts = Array.from(block.matchAll(/<AbstractText[^>]*>([\s\S]*?)<\/AbstractText>/gi)).map((m) =>
      stripHtmlTags(m[1])
    );
    const abstractText = abstractParts.join(' ').trim();

    if (title || pmid) {
      articles.push(
        `PMID: ${pmid}\nPublished: ${year || 'Unknown'}${journal ? ` | Journal: ${journal}` : ''}\nTitle: ${
          title || 'Untitled'
        }\nURL: https://pubmed.ncbi.nlm.nih.gov/${pmid}/\nAbstract: ${
          abstractText ? abstractText.slice(0, 950) : 'No abstract available.'
        }`
      );
    }
  }

  if (articles.length === 0) return 'No output found';
  return truncateText(articles.join('\n\n'));
}

export const TOOL_REPO: Record<ToolName, (query: string) => Promise<string>> = {
  duckduckgo_search: runDuckDuckGoSearch,
  wikipedia: runWikipediaQuery,
  arxiv: runArxivQuery,
  pubmed: runPubmedQuery,
};

export function isValidToolName(name: string): name is ToolName {
  return Object.prototype.hasOwnProperty.call(TOOL_REPO, name);
}
