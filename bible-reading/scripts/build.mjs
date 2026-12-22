// Builds the site files in source/bible/ (served at https://mushding.github.io/bible/):
//   index.html  <- bible-reading/page/index.html
//   plan.json   <- data/plan.json, with book, chapter, verse range and Chinese reference added
//   day/<id>.json <- notes/<id>.json, comics/<id>.json and the reference links of that night (one file a night)
//   art.html, art.json <- the picture library, to look through
//   q.json      <- { id: 默想問題 } for the widget
// text/<book>.json is written by text.mjs and left as it is.
// Run: node bible-reading/scripts/build.mjs   (then verify.mjs)
import { readFileSync, writeFileSync, readdirSync, copyFileSync, rmSync, existsSync, mkdirSync } from "node:fs";
import { BOOKS, BOOK, parseId, refOf } from "./books.mjs";
import { readComic, comicForPage, galleryForPage } from "./comic.mjs";
import { CATALOG, SOURCES, urlOf } from "./art.mjs";
import { refsFor } from "./refs.mjs";

const here = p => new URL("../" + p, import.meta.url);
const site = p => new URL("../../source/bible/" + p, import.meta.url);

const plan = JSON.parse(readFileSync(here("data/plan.json"), "utf8")).map(p => {
  const { book, ch, range } = parseId(p.id);
  return { ...p, book, ch, range, ref: refOf(p.id) };
});
const notes = {};
for (const f of readdirSync(here("notes")).filter(f => f.endsWith(".json")).sort()) {
  const n = JSON.parse(readFileSync(here("notes/" + f), "utf8"));
  notes[n.id] = n;
}
mkdirSync(site("day"), { recursive: true });
let comics = 0;
for (const p of plan) {
  const note = notes[p.id], c = readComic(p.id);
  if (!note && !c) { delete p.day; if (existsSync(site("day/" + p.id + ".json"))) rmSync(site("day/" + p.id + ".json")); continue; }
  p.day = 1; if (c) comics++;
  const { refs = [], ...rest } = note || {};
  writeFileSync(site("day/" + p.id + ".json"), JSON.stringify({ note: note ? rest : undefined, comic: c ? comicForPage(c) : undefined, art: c ? galleryForPage(c) : undefined, refs: refsFor(p.id, refs) }));
}
copyFileSync(here("page/index.html"), site("index.html"));
copyFileSync(here("page/art.html"), site("art.html"));
writeFileSync(site("plan.json"), JSON.stringify({ books: BOOKS, plan }));
writeFileSync(site("art.json"), JSON.stringify({ sources: SOURCES, books: Object.fromEntries(BOOKS.map(b => [b.key, b.name])), art: CATALOG.map(e => ({ id: e.id, set: e.set, ref: e.ref, d: e.d, f: e.f, src: urlOf(e, 500) })) }));
if (existsSync(site("notes.json"))) rmSync(site("notes.json"));   // replaced by day/
writeFileSync(site("q.json"), JSON.stringify(Object.fromEntries(Object.values(notes).map(n => [n.id, n.q]))));
if (existsSync(site("data.json"))) rmSync(site("data.json"));   // the first, Mark-only version
console.log(`build: ${plan.length} nights, ${Object.keys(notes).length} notes, ${comics} comics`);
