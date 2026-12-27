import assert from "node:assert/strict";
import test, { after } from "node:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

const server = await createServer({
  configFile: false,
  server: { middlewareMode: true, hmr: false, watch: null },
  optimizeDeps: { noDiscovery: true },
});
after(() => server.close());
const { Markdown } = await server.ssrLoadModule("/src/components/Markdown.tsx");
const render = (text, citations) => renderToStaticMarkup(createElement(Markdown, { text, citations }));

test("numbers follow the reply and duplicate ranges share a number", () => {
  const html = render("See `src/a.py:L4-L6` then b.py:L8 and ./src/a.py:L4-6.", [
    { file_path: "b.py", start_line: 8, end_line: 8 },
    { file_path: "src\\a.py", start_line: 4, end_line: 6 },
    { file_path: "src/a.py", start_line: 22, end_line: 23 },
  ]);
  assert.deepEqual([...html.matchAll(/class="citation-inline-btn"[^>]*>(\d+)/g)].map(m => m[1]), ["1", "2", "1"]);
  assert.match(html, /2 tệp · 3 đoạn/);
  assert.doesNotMatch(html, /<details[^>]*open/);
  assert.equal(html.match(/class="source-path"/g).length, 2);
  assert.match(html, /Nguồn 3, mở src\/a.py:L22–L23/);
});

test("reference-only footer is folded without removing meaningful text or code examples", () => {
  const html = render("Nguồn: mô tả\nNguồn: `file.py:L12`\n```py\nexample.py:L1\n```");
  assert.match(html, /Nguồn: mô tả/);
  assert.match(html, /1 tệp · 1 đoạn/);
  assert.match(html, /<code>example.py:L1<\/code>/);
  assert.doesNotMatch(html, /citation-inline-btn/);
});

test("answers without sources keep ordinary Markdown", () => {
  assert.doesNotMatch(render("Use `file.py`"), /details|citation-inline-btn/);
});

test("same filename in different folders keeps separate targets and symbols", () => {
  const html = render("**api/main.py:L5** and cli/main.py:L5", [
    { file_path: "api/main.py", start_line: 5, end_line: 5, symbol: "run" },
  ]);
  assert.match(html, /2 tệp · 2 đoạn/);
  assert.match(html, /title="api\/main.py:L5 \(run\)"/);
  assert.match(html, /Nguồn 2, mở cli\/main.py:L5/);
});

test("a list of sources retains multiple ranges while prose remains visible", () => {
  const html = render("Nguồn: xem thêm app.py:L8\nSources: app.py:L8, app.py:L9-13");
  assert.match(html, /Nguồn: xem thêm/);
  assert.match(html, /1 tệp · 2 đoạn/);
  assert.match(html, /Nguồn 2, mở app.py:L9–L13/);
  assert.doesNotMatch(html, /Sources:/);
});
