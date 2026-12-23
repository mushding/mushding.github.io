// Comics: reads comics/<id>.json, checks one, and turns it into what the page needs. Used by build.mjs, verify.mjs and check.mjs.
import { readFileSync, existsSync } from "node:fs";
import { BOOK, parseId, refOf } from "./books.mjs";
import { ART, SOURCES, urlOf, pageOf } from "./art.mjs";

const site = p => new URL("../../source/bible/" + p, import.meta.url);
const TEXT = {};
export const verses = (book, ch) => (TEXT[book] ??= JSON.parse(readFileSync(site("text/" + book + ".json"), "utf8")))[ch - 1] || [];
export const KINDS = ["故事", "律法", "數字名單", "詩歌", "智慧", "先知", "書信", "異象"];
export const bare = s => s.replace(/（[^）]*）|〔[^〕]*〕/g, "").replace(/甚麼/g, "什麼").replace(/[裏]/g, "裡").replace(/作/g, "做").replace(/麼/g, "嗎").replace(/什嗎/g, "什麼").replace(/[\s，。；：、！？「」『』（）─—…,.!?;:]/g, "");
// A text to look quotations up in: once with what stands in brackets (translators' notes, asides), once without.
export const hay = t => bare(t) + "|" + bare(t.replace(/[（）]/g, ""));
const len = s => [...s].length;
// True if each piece of the quotation (cut at ……) stands in the text, whatever the punctuation.
export const quoted = (t, all) => t.split(/…+/).map(bare).filter(Boolean).every(x => all.includes(x));

export function chapterText(id) { const { book, ch, range } = parseId(id), v = verses(book, ch); return range ? v.slice(range[0] - 1, range[1]) : v; }

// Diagram types and the fields each one needs.
const DIA = {
  table: d => d.cols?.length >= 2 && d.cols.length <= 4 && d.rows?.length >= 2 && d.rows.length <= 12 && d.rows.every(r => r.length === d.cols.length),
  steps: d => d.items?.length >= 2 && d.items.length <= 10 && d.items.every(x => x.k),
  chain: d => d.items?.length >= 2 && d.items.length <= 9 && d.items.every(x => typeof x === "string"),
  size: d => d.items?.length >= 1 && d.items.length <= 4 && d.items.every(x => x.name && x.l > 0 && x.h > 0),
  duo: d => [d.left, d.right].every(x => x?.k && x.items?.length >= 1 && x.items.length <= 6),
  bars: d => d.items?.length >= 2 && d.items.length <= 13 && d.items.every(x => x.length === 2 && x[1] > 0),
  camp: d => d.center && ["n", "e", "s", "w"].every(k => Array.isArray(d[k])),
};

export function checkComic(c, id) {
  const bad = [], say = m => bad.push(m), text = chapterText(id), all = hay(text.join("")), { range } = parseId(id), lo = range ? range[0] : 1, hi = range ? range[1] : text.length;
  if (c.id !== id) say(`id 是 ${c.id}，應該是 ${id}`);
  if (!KINDS.includes(c.kind)) say("kind 要是：" + KINDS.join("／"));
  const ps = c.panels || [];
  if (ps.length < 4 || ps.length > 6) say(`要 4–6 格，現在 ${ps.length} 格`);
  const pics = ps.filter(p => p.img);
  if (pics.length < 2) say("至少 2 格要有圖");
  if (ps.length - pics.length > 3) say("圖解最多 3 格");
  if (new Set(pics.map(p => p.img)).size !== pics.length) say("同一張圖在同一章用了兩次");
  if (new Set(pics.map(p => ART[p.img]?.set)).size > 3) say("一章最多混用 3 套圖");
  let words = 0, slot = 0;
  for (const p of ps) { if (p.wide) { if (slot % 2) say("寬格（wide）前面要是雙數格，不然電腦上會留一個空位"); slot += 2; } else slot++; }
  ps.forEach((p, i) => {
    const at = `第 ${i + 1} 格：`;
    if (!!p.img === !!p.dia) say(at + "要有 img 或 dia，只能有一個");
    if (p.img && !ART[p.img]) say(at + `圖庫沒有 ${p.img}`);
    if (p.dia && (!DIA[p.dia.type] || !p.dia.title || !DIA[p.dia.type](p.dia))) say(at + `圖解 ${p.dia.type} 的欄位不對（見 SKILL.md）`);
    if (!p.cap || len(p.cap) < 8 || len(p.cap) > 64) say(at + `cap 要 8–64 字，現在 ${len(p.cap || "")} 字`);
    for (const m of (p.v || "").matchAll(/\d+/g)) if (+m[0] < lo || +m[0] > hi) say(at + `節數 ${m[0]} 超出 ${lo}–${hi}`);
    if (!p.v && !p.ref) say(at + "要有 v（節數），或 ref（別處經文）");
    for (const [k, t] of [["say", p.say?.t], ["quote", p.quote]]) {
      if (!t) continue; words++;
      if (len(t) > 40) say(at + `${k} 超過 40 字`);
      let where = all;
      const ref = k === "say" ? p.say.ref || p.ref : p.ref;
      if (ref) { const m = /^([0-9a-z]{3})-(\d+):(\d+)(?:[–-](\d+))?$/.exec(ref); if (!m || !BOOK[m[1]]) { say(at + `ref「${ref}」要寫成 jhn-1:29`); continue; } where = hay(verses(m[1], +m[2]).slice(m[3] - 1, m[4] || m[3]).join("")); }
      if (!quoted(t, where)) say(at + `${k}「${t}」不是和合本原文${ref ? "（" + ref + "）" : ""}`);
    }
    if (p.say && (!p.say.who || !["l", "r", "c"].includes(p.say.at))) say(at + "say 要有 who 和 at（l、r 或 c）");
    if (p.say && p.quote) say(at + "say 和 quote 只能有一個");
  });
  if (words < 2) say("至少 2 格要引用經文（say 或 quote）");
  for (const g of c.gallery || []) { if (!ART[g.img]) say(`gallery 圖庫沒有 ${g.img}`); if (!g.cap || len(g.cap) > 60) say(`gallery ${g.img} 的 cap 要 60 字以內`); if (ps.some(p => p.img === g.img)) say(`gallery ${g.img} 已經在漫畫裡`); }
  if ((c.gallery || []).length > 3) say("gallery 最多 3 張");
  return bad;
}

const refText = r => { const m = /^([0-9a-z]{3})-(\d+):(.+)$/.exec(r); return BOOK[m[1]].name + " " + m[2] + ":" + m[3]; };
const artFields = e => ({ src: urlOf(e), page: pageOf(e), credit: SOURCES[e.set].credit, license: SOURCES[e.set].license });
// The catalogue says where the main face is. A panel is 4:3, so an upright picture shows only about 56% of its height:
// turn "the face is at f" into the object-position that puts the face a third of the way down the panel.
function cropOf(e) {
  const m = /^(\d+)% (\d+)%$/.exec(e.pos || "");
  if (!m || e.o !== "p") return e.pos;
  return `${m[1]}% ${Math.round(Math.max(0, Math.min(1, (m[2] / 100 - 0.3) / 0.4375)) * 100)}%`;
}
export function comicForPage(c) {
  const chapter = parseId(c.id), here = chapter.book + "-" + chapter.ch, sets = new Set();
  const panels = c.panels.map(p => {
    if (p.dia) return { dia: p.dia, v: p.v, cap: p.cap, wide: p.wide, quote: p.quote, refText: p.ref ? refText(p.ref) : undefined };
    const e = ART[p.img]; sets.add(e.set);
    return { src: urlOf(e), alt: e.d || p.cap, v: p.v, cap: p.cap, say: p.say, quote: p.quote, refText: p.say?.ref || p.ref ? refText(p.say?.ref || p.ref) : undefined, pos: p.pos || cropOf(e), from: e.ref && e.ref !== here && existsRef(e.ref) ? refOf(e.ref) : undefined };
  });
  return { panels, credits: [...sets].map(s => ({ credit: SOURCES[s].credit, license: SOURCES[s].license, licenseUrl: SOURCES[s].licenseUrl })) };
}
const existsRef = r => { try { parseId(r); return true; } catch { return false; } };
export const galleryForPage = c => (c.gallery || []).map(g => ({ ...artFields(ART[g.img]), cap: g.cap }));
export const comicPath = id => new URL("../comics/" + id + ".json", import.meta.url);
export const readComic = id => existsSync(comicPath(id)) ? JSON.parse(readFileSync(comicPath(id), "utf8")) : null;
