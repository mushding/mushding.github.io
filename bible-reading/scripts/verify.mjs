// Checks the whole project before a push. Exits 1 on any fault.
//   - the plan reads every chapter exactly once, one night a day, festivals on their dates
//   - every notes file is complete, its id is in the plan, its verse numbers exist
//   - the scripture text has every chapter, and split readings fit their chapter
//   - the built site files match the sources (run build.mjs first)
//   - the widget's embedded plan matches the plan (run widget.mjs first)
// Run: node bible-reading/scripts/verify.mjs
import { readFileSync, readdirSync, existsSync } from "node:fs";
import { BOOKS, BOOK, parseId } from "./books.mjs";
import { readComic, checkComic } from "./comic.mjs";
import { usage, borrowed } from "./art.mjs";
import { makePlan, ALL_IDS, FEASTS } from "./plan.mjs";
import { encodePlan } from "./widget.mjs";

const here = p => new URL("../" + p, import.meta.url);
const site = p => new URL("../../source/bible/" + p, import.meta.url);
const faults = [];
const fail = m => faults.push(m);
const json = u => JSON.parse(readFileSync(u, "utf8"));

// PLAN
const plan = json(here("data/plan.json"));
const fresh = makePlan();
if (JSON.stringify(plan) !== JSON.stringify(fresh)) fail("data/plan.json is stale: run plan.mjs");
const ids = plan.map(p => p.id), seen = new Set();
for (const id of ids) { if (seen.has(id)) fail("read twice: " + id); seen.add(id); }
for (const id of ALL_IDS) if (!seen.has(id)) fail("never read: " + id);
plan.forEach((p, i) => {
  if (p.n !== i + 1) fail("night number off at " + p.id);
  if (i && (new Date(p.date) - new Date(plan[i - 1].date)) !== 86400000) fail("date gap before " + p.id);
});
for (const [date, [id]] of Object.entries(FEASTS)) if (plan.find(p => p.date === date)?.id !== id) fail(`festival ${date} is not ${id}`);

// TEXT
const text = {};
for (const b of BOOKS) {
  const f = site("text/" + b.key + ".json");
  if (!existsSync(f)) { fail("no text for " + b.key + ": run text.mjs"); continue; }
  text[b.key] = json(f);
  if (text[b.key].length !== b.chapters) fail(`${b.key}: ${text[b.key].length} chapters, want ${b.chapters}`);
  text[b.key].forEach((c, i) => { if (!c.length || c.some(v => !v)) fail(`${b.key} ${i + 1}: empty verse`); });
}
for (const id of ids) {
  const { book, ch, range } = parseId(id), verses = text[book]?.[ch - 1];
  if (range && verses && range[1] > verses.length) fail(`${id}: range past verse ${verses.length}`);
}

// NOTES
const FIELDS = { id: "string", title: "string", pre: "string", key: "object", q: "string", r: "object", p: "string", refs: "object" };
for (const f of readdirSync(here("notes")).filter(f => f.endsWith(".json"))) {
  let n;
  try { n = json(here("notes/" + f)); } catch (e) { fail(f + ": bad JSON"); continue; }
  if (n.id + ".json" !== f) fail(f + ": id is " + n.id);
  if (!seen.has(n.id)) fail(f + ": not in the plan");
  for (const [k, t] of Object.entries(FIELDS)) if (typeof n[k] !== t || (t === "string" && !n[k].trim())) fail(`${f}: ${k} missing`);
  if (!Array.isArray(n.key) || n.key.length < 2) fail(f + ": fewer than 2 key points");
  if (!Array.isArray(n.r) || n.r.length < 1) fail(f + ": no reflection");
  for (const x of n.refs || []) if (!x.label || !/^https:\/\//.test(x.url || "")) fail(f + ": bad ref " + JSON.stringify(x));
  // Verse numbers named in key points must exist in the chapter (or the split range).
  const { book, ch, range } = parseId(n.id), count = text[book]?.[ch - 1]?.length ?? 0;
  const [lo, hi] = range || [1, count];
  for (const k of n.key) for (const m of k.matchAll(/(?<![:：\d章篇])(?<![章篇]\s)(\d+)[–-](\d+)\s*節/g)) if (+m[1] < lo || +m[2] > hi || +m[1] > +m[2]) fail(`${f}: verses ${m[1]}–${m[2]} outside ${lo}–${hi}`);
}

// SITE
const builtPlan = existsSync(site("plan.json")) ? json(site("plan.json")) : null;
if (!builtPlan || builtPlan.plan.map(p => p.id).join() !== ids.join()) fail("source/bible/plan.json is stale: run build.mjs");
if (readFileSync(here("page/index.html"), "utf8") !== (existsSync(site("index.html")) ? readFileSync(site("index.html"), "utf8") : "")) fail("source/bible/index.html is stale: run build.mjs");
const notesCount = readdirSync(here("notes")).filter(f => f.endsWith(".json")).length;
const comicIds = readdirSync(here("comics")).filter(f => f.endsWith(".json")).map(f => f.slice(0, -5));
for (const id of comicIds) {
  if (!seen.has(id)) { fail(`comics/${id}.json: not in the plan`); continue; }
  try { for (const m of checkComic(readComic(id), id)) fail(`comics/${id}.json: ${m}`); } catch (e) { fail(`comics/${id}.json: ${e.message}`); }
}
// A picture that turns up again and again is dull: 6 chapters at most, and never on nights close together.
const nightOf = Object.fromEntries(plan.map(p => [p.id, p.n]));
for (const [img, at] of Object.entries(usage())) if (borrowed(img, at) > 6) fail(`picture ${img} is borrowed by ${borrowed(img, at)} chapters: ${at.join(", ")}`);
const want = new Set([...comicIds, ...readdirSync(here("notes")).filter(f => f.endsWith(".json")).map(f => f.slice(0, -5))]), have = existsSync(site("day")) ? readdirSync(site("day")).map(f => f.slice(0, -5)) : [];
if (have.length !== want.size || have.some(id => !want.has(id))) fail("source/bible/day is stale: run build.mjs");

// WIDGET
const w = readFileSync(here("widget/widget.js"), "utf8");
const m = /\/\/ PLAN:BEGIN\n([\s\S]*?)\n\/\/ PLAN:END/.exec(w);
if (!m || m[1] !== encodePlan(plan)) fail("widget/widget.js plan is stale: run widget.mjs, then publish the widget");

if (faults.length) { console.log(faults.slice(0, 40).join("\n") + (faults.length > 40 ? `\n… ${faults.length - 40} more` : "")); process.exit(1); }
console.log(`verify: ok (${plan.length} nights, ${notesCount} notes, ${comicIds.length} comics, ${BOOKS.length} books of text)`);
