// Builds the site files in source/bible/ (served at https://mushding.github.io/bible/):
//   index.html  <- bible-reading/page/index.html
//   plan.json   <- data/plan.json, with book, chapter, verse range and Chinese reference added
//   notes.json  <- every notes/<id>.json, keyed by id
//   q.json      <- { id: 默想問題 } for the widget
// text/<book>.json is written by text.mjs and left as it is.
// Run: node bible-reading/scripts/build.mjs   (then verify.mjs)
import { readFileSync, writeFileSync, readdirSync, copyFileSync, rmSync, existsSync } from "node:fs";
import { BOOKS, parseId, refOf } from "./books.mjs";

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
copyFileSync(here("page/index.html"), site("index.html"));
writeFileSync(site("plan.json"), JSON.stringify({ books: BOOKS, plan }));
writeFileSync(site("notes.json"), JSON.stringify(notes));
writeFileSync(site("q.json"), JSON.stringify(Object.fromEntries(Object.values(notes).map(n => [n.id, n.q]))));
if (existsSync(site("data.json"))) rmSync(site("data.json"));   // the first, Mark-only version
console.log(`build: ${plan.length} nights, ${Object.keys(notes).length} notes`);
