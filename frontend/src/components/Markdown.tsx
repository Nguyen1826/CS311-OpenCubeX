import { useState, type ReactNode } from "react";
import type { Citation } from "../types";

type OpenFile = (path: string, startLine?: number, endLine?: number) => void;

const CITATION_RE = /([A-Za-z0-9_./\\-]+\.[A-Za-z0-9_]+):L(\d+)(?:-L?(\d+))?/g;
const INLINE_RE = /(`[^`\n]+`|\*\*[^*\n]+\*\*)/g;

const normalizePath = (p: string) => p.trim().replace(/\\/g, "/").replace(/^(?:\.\/+|\/+)/, "");

const fromMatch = (m: RegExpMatchArray): Citation => ({
  file_path: m[1], start_line: Number(m[2]), end_line: Number(m[3] ?? m[2]),
});

function createSourceIndex(onOpenFile?: OpenFile) {
  type Source = {
    number: number;
    action: { title: string; "aria-label": string; onClick: () => void };
  };
  const files = new Map<string, Map<string, Source>>();
  let count = 0;

  function add(c: Citation) {
    const path = normalizePath(c.file_path);
    const start = c.start_line > 0 ? c.start_line : 1;
    const end = c.end_line >= start ? c.end_line : start;
    const range = end === start ? `L${start}` : `L${start}–L${end}`;
    const ranges = files.get(path) ?? new Map<string, Source>();
    if (!files.has(path)) files.set(path, ranges);
    const existing = ranges.get(range);
    if (existing) {
      if (c.symbol) existing.action.title = `${path}:${range} (${c.symbol})`;
      return existing;
    }
    const number = ++count;
    const source = {
      number,
      action: {
        title: `${path}:${range}${c.symbol ? ` (${c.symbol})` : ""}`,
        "aria-label": `Nguồn ${number}, mở ${path}:${range}`,
        onClick: () => onOpenFile?.(path, start, end),
      },
    };
    ranges.set(range, source);
    return source;
  }
  return { files, add, get count() { return count; } };
}
type SourceIndex = ReturnType<typeof createSourceIndex>;

function SourceList({ sources }: { sources: SourceIndex }) {
  if (!sources.count) return null;
  return (
    <details className="answer-sources" aria-label="Source citations">
      <summary>
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
          <path d="M4 4h5q3 0 3 3 0-3 3-3h5v15h-5q-3 0-3 2 0-2-3-2H4Z M12 7v14" />
        </svg>
        Nguồn <span>{sources.files.size} tệp · {sources.count} đoạn</span>
      </summary>
      {Array.from(sources.files, ([path, ranges]) => {
        const split = path.lastIndexOf("/") + 1;
        return (
          <div className="source-file" key={path}>
            <span className="source-path" title={path}>
              {path.slice(0, split)}<strong>{path.slice(split)}</strong>
            </span>
            <div className="source-ranges">
              {Array.from(ranges, ([range, source]) => (
                <button type="button" key={range} {...source.action}>
                  <span>{source.number}</span>{range}
                </button>
              ))}
            </div>
          </div>
        );
      })}
    </details>
  );
}

function renderCitations(text: string, keyBase: string, sources: SourceIndex): ReactNode[] {
  const nodes: ReactNode[] = [];
  const re = new RegExp(CITATION_RE.source, "g");
  let last = 0;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) nodes.push(text.slice(last, m.index));
    const source = sources.add(fromMatch(m));
    nodes.push(
      <button
        key={`${keyBase}-c${m.index}`}
        type="button"
        className="citation-inline-btn"
        {...source.action}
      >{source.number}</button>,
    );
    last = m.index + m[0].length;
  }
  if (last < text.length) nodes.push(text.slice(last));
  return nodes;
}

function renderInline(text: string, keyBase: string, sources: SourceIndex): ReactNode[] {
  const nodes: ReactNode[] = [];
  const parts = text.split(INLINE_RE);
  parts.forEach((part, i) => {
    if (!part) return;
    const key = `${keyBase}-${i}`;
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      const inner = part.slice(1, -1);
      if (new RegExp(`^${CITATION_RE.source}$`).test(inner)) {
        nodes.push(...renderCitations(inner, key, sources));
      } else {
        nodes.push(<code key={key} className="md-inline-code">{inner}</code>);
      }
    } else if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      nodes.push(<strong key={key}>{renderCitations(part.slice(2, -2), key, sources)}</strong>);
    } else {
      nodes.push(...renderCitations(part, key, sources));
    }
  });
  return nodes;
}

function withLineBreaks(lines: string[], keyBase: string, sources: SourceIndex): ReactNode[] {
  return lines.flatMap((line, i) => {
    const content = renderInline(line, `${keyBase}-l${i}`, sources);
    return i === 0 ? content : [<br key={`${keyBase}-br${i}`} />, ...content];
  });
}

function CodeBlock({ code, lang }: { code: string; lang: string }) {
  const [copied, setCopied] = useState(false);
  const copy = () => {
    void navigator.clipboard?.writeText(code).then(() => {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    });
  };
  return (
    <div className="md-codeblock">
      <div className="md-codeblock-head">
        <span>{lang || "code"}</span>
        <button type="button" onClick={copy}>{copied ? "Copied" : "Copy"}</button>
      </div>
      <pre><code>{code}</code></pre>
    </div>
  );
}

const LIST_ITEM = /^\s*(?:[-*•]|\d+[.)])\s+/;
const ORDERED_ITEM = /^\s*\d+[.)]\s+/;

export function Markdown({ text, onOpenFile, citations = [] }: {
  text: string; onOpenFile?: OpenFile; citations?: Citation[];
}) {
  const sources = createSourceIndex(onOpenFile);
  const footer: Citation[] = [];
  let inFence = false;
  const lines = text.replace(/\r\n/g, "\n").split("\n").filter(line => {
    if (/^\s*```/.test(line)) inFence = !inFence;
    if (inFence) return true;
    const body = /^\s*(?:Nguồn|Sources?)\s*:\s*(.+)$/i.exec(line)?.[1];
    if (!body) return true;
    const matches = Array.from(body.matchAll(CITATION_RE));
    if (!matches.length || /[^\s`,;|·.()[\]]/.test(body.replace(CITATION_RE, ""))) return true;
    footer.push(...matches.map(fromMatch));
    return false;
  });
  const blocks: ReactNode[] = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const key = `b${i}`;

    const fence = /^\s*```(\S*)/.exec(line);
    if (fence) {
      const body: string[] = [];
      i++;
      while (i < lines.length && !/^\s*```/.test(lines[i])) body.push(lines[i++]);
      i++;
      blocks.push(<CodeBlock key={key} code={body.join("\n")} lang={fence[1]} />);
      continue;
    }

    if (!line.trim()) {
      i++;
      continue;
    }

    const heading = /^(#{1,4})\s+(.*)$/.exec(line);
    if (heading) {
      const level = Math.min(heading[1].length + 2, 6);
      const Tag = `h${level}` as "h3" | "h4" | "h5" | "h6";
      blocks.push(<Tag key={key} className="md-heading">{renderInline(heading[2], key, sources)}</Tag>);
      i++;
      continue;
    }

    if (LIST_ITEM.test(line)) {
      const ordered = ORDERED_ITEM.test(line);
      const items: string[][] = [];
      while (i < lines.length && (LIST_ITEM.test(lines[i]) || (/^\s{2,}\S/.test(lines[i]) && items.length))) {
        if (LIST_ITEM.test(lines[i])) items.push([lines[i].replace(LIST_ITEM, "")]);
        else items[items.length - 1].push(lines[i].trim());
        i++;
      }
      const ListTag = ordered ? "ol" : "ul";
      blocks.push(
        <ListTag key={key} className="md-list">
          {items.map((item, j) => (
            <li key={j}>{withLineBreaks(item, `${key}-${j}`, sources)}</li>
          ))}
        </ListTag>,
      );
      continue;
    }

    if (/^\s*>/.test(line)) {
      const quote: string[] = [];
      while (i < lines.length && /^\s*>/.test(lines[i])) quote.push(lines[i++].replace(/^\s*>\s?/, ""));
      blocks.push(<blockquote key={key} className="md-quote">{withLineBreaks(quote, key, sources)}</blockquote>);
      continue;
    }

    const para: string[] = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^\s*```/.test(lines[i]) &&
      !/^#{1,4}\s/.test(lines[i]) &&
      !LIST_ITEM.test(lines[i]) &&
      !/^\s*>/.test(lines[i])
    ) {
      para.push(lines[i++]);
    }
    blocks.push(<p key={key}>{withLineBreaks(para, key, sources)}</p>);
  }

  // Number visible references first, even when the API returns a different order.
  for (const c of [...footer, ...citations]) {
    if (c.file_path?.trim()) sources.add(c);
  }
  return <div className="md">{blocks}<SourceList sources={sources} /></div>;
}
