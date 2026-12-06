/** Strict sanitization & URL protocol guards for rendered answers and citations. */

export function sanitizeExternalUrl(rawUrl: string | null | undefined): string | null {
  if (!rawUrl || !rawUrl.trim()) {
    return null;
  }
  try {
    const parsed = new URL(rawUrl.trim());
    if (parsed.protocol === "https:" || parsed.protocol === "http:") {
      return parsed.toString();
    }
    return null;
  } catch {
    return null;
  }
}

export interface TextSegment {
  type: "text" | "bold" | "code" | "citation";
  value: string;
  citationId?: string;
}

const INLINE_TOKEN_RE = /(\[CIT-\d+\]|\*\*[^*\n]+\*\*|`[^`\n]+`)/g;

/**
 * Safely tokenize a single line of assistant text without evaluating HTML.
 * Supports bold spans, inline code, and inline citation tags like `[CIT-1]`.
 */
export function parseSafeInlineSegments(line: string): TextSegment[] {
  const cleanLine = line.replace(/<[^>]*>/g, "");
  const segments: TextSegment[] = [];
  let cursor = 0;

  for (const match of cleanLine.matchAll(INLINE_TOKEN_RE)) {
    const idx = match.index ?? 0;
    if (idx > cursor) {
      segments.push({ type: "text", value: cleanLine.slice(cursor, idx) });
    }
    const token = match[0];
    if (token.startsWith("[CIT-") && token.endsWith("]")) {
      const citId = token.slice(1, -1);
      segments.push({ type: "citation", value: token, citationId: citId });
    } else if (token.startsWith("**") && token.endsWith("**")) {
      segments.push({ type: "bold", value: token.slice(2, -2) });
    } else if (token.startsWith("`") && token.endsWith("`")) {
      segments.push({ type: "code", value: token.slice(1, -1) });
    }
    cursor = idx + token.length;
  }

  if (cursor < cleanLine.length) {
    segments.push({ type: "text", value: cleanLine.slice(cursor) });
  }

  return segments;
}

export interface MarkdownBlock {
  type: "paragraph" | "list";
  lines: string[];
}

/**
 * Parse sanitized Markdown text into safe paragraph and unordered-list blocks.
 * Never outputs raw HTML or allows javascript:/data: injection.
 */
export function parseSafeMarkdownBlocks(rawText: string): MarkdownBlock[] {
  const normalized = rawText.replace(/\r\n/g, "\n").trim();
  if (!normalized) {
    return [];
  }

  const blocks: MarkdownBlock[] = [];
  let currentList: string[] = [];
  let currentPara: string[] = [];

  const flushList = () => {
    if (currentList.length > 0) {
      blocks.push({ type: "list", lines: currentList });
      currentList = [];
    }
  };

  const flushPara = () => {
    if (currentPara.length > 0) {
      blocks.push({ type: "paragraph", lines: currentPara });
      currentPara = [];
    }
  };

  for (const rawLine of normalized.split("\n")) {
    const trimmed = rawLine.trim();
    if (!trimmed) {
      flushList();
      flushPara();
      continue;
    }
    const listMatch = /^(?:[-*]|\d+\.)\s+(.+)$/.exec(trimmed);
    if (listMatch) {
      flushPara();
      currentList.push(listMatch[1]);
    } else {
      flushList();
      currentPara.push(trimmed);
    }
  }

  flushList();
  flushPara();
  return blocks;
}
