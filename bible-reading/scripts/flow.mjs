// The production line: one chapter, one agent, one fixed set of files.
//   node scripts/flow.mjs status               how many nights are done, by book
//   node scripts/flow.mjs next 8               the next nights that miss a note or a comic, in reading order (skips claimed ones)
//   node scripts/flow.mjs claim gen-1 gen-2    mark them as being worked on (work/claims.json, not in git)
//   node scripts/flow.mjs brief gen-1          everything the agent of that chapter needs, in one read
//   node scripts/flow.mjs check gen-1          the finished files against every rule; must print ok
//   node scripts/flow.mjs release gen-1        give a claim back
import { readFileSync, writeFileSync, existsSync, mkdirSync } from "node:fs";
import { BOOKS, BOOK, parseId, refOf } from "./books.mjs";
import { CATALOG, ART, usage } from "./art.mjs";
import { checkComic, readComic, chapterText, KINDS, hay, quoted } from "./comic.mjs";
import { refsFor } from "./refs.mjs";

const here = p => new URL("../" + p, import.meta.url), json = p => JSON.parse(readFileSync(here(p), "utf8"));
const PLAN = json("data/plan.json"), at = Object.fromEntries(PLAN.map((p, i) => [p.id, i]));
const note = id => existsSync(here(`notes/${id}.json`)) ? json(`notes/${id}.json`) : null;
const done = id => !!note(id) && existsSync(here(`comics/${id}.json`));
const CLAIMS = here("work/claims.json"), claims = existsSync(CLAIMS) ? JSON.parse(readFileSync(CLAIMS, "utf8")) : {};
const save = () => { mkdirSync(here("work/"), { recursive: true }); writeFileSync(CLAIMS, JSON.stringify(claims)); };
const len = s => [...s].length;

// The kind of chapter decides how it is drawn. A first guess; the agent may choose another.
const RANGE = (a, b) => Array.from({ length: b - a + 1 }, (_, i) => a + i);
const LAW = { exo: [...RANGE(20, 31), ...RANGE(35, 40)], lev: RANGE(1, 27), num: [5, 6, 8, 9, 15, 18, 19, 28, 29, 30, 35, 36], deu: RANGE(4, 30) };
const LIST = { gen: [5, 10, 36], num: [1, 2, 3, 4, 7, 26, 33, 34], jos: RANGE(12, 21), "1ch": [...RANGE(1, 9), 12, ...RANGE(23, 27)], ezr: [2, 8], neh: [3, 7, 11, 12] };
export function kindOf(id) {
  const { book: b, ch } = parseId(id);
  if (LAW[b]?.includes(ch)) return "律法";
  if (LIST[b]?.includes(ch)) return "數字名單";
  if (["psa", "sng", "lam"].includes(b)) return "詩歌";
  if (["pro", "ecc"].includes(b) || (b === "job" && ch > 2 && ch < 42)) return "智慧";
  if (b === "rev" ? ![2, 3].includes(ch) : (b === "dan" && ch > 6) || (b === "zec" && ch < 7) || (b === "ezk" && [1, 8, 9, 10, 37, ...RANGE(40, 48)].includes(ch))) return "異象";
  if ("isa jer ezk hos jol amo oba mic nam hab zep hag zec mal".split(" ").includes(b)) return "先知";
  if ("rom 1co 2co gal eph php col 1th 2th 1ti 2ti tit phm heb jas 1pe 2pe 1jn 2jn 3jn jud rev".split(" ").includes(b)) return "書信";
  return "故事";
}
const SAMPLE = { 故事: "mrk-2", 律法: "lev-1", 數字名單: "num-2", 詩歌: "psa-42", 智慧: "psa-42", 先知: "hag-1", 書信: "rom-4", 異象: "hag-1" };

function checkNote(n, id) {
  const bad = [], verses = chapterText(id), { range } = parseId(id), lo = range ? range[0] : 1, hi = range ? range[1] : verses.length;
  if (n.id !== id) bad.push("notes id 不對");
  for (const [k, a, b] of [["title", 2, 12], ["pre", 50, 200], ["q", 10, 60], ["p", 15, 140]]) { const l = len(n[k] || ""); if (l < a || l > b) bad.push(`notes ${k} 要 ${a}–${b} 字，現在 ${l}`); }
  if (!Array.isArray(n.key) || n.key.length < 2 || n.key.length > 4) bad.push("notes key 要 2–4 段");
  for (const k of n.key || []) { const m = /^(\d+)(?:[–-](\d+))?\s*節：/.exec(k); if (!m) bad.push(`notes key 要用「a–b 節：」開頭：${k.slice(0, 12)}`); else if (+m[1] < lo || +(m[2] || m[1]) > hi) bad.push(`notes key 節數超出 ${lo}–${hi}`); if (len(k) > 190) bad.push("notes key 一段最多 190 字"); }
  if (!Array.isArray(n.r) || n.r.length < 1 || n.r.length > 3) bad.push("notes r 要 1–3 題");
  if (!Array.isArray(n.refs)) bad.push("notes 要有 refs（可以是空的 []）");
  for (const x of n.refs || []) if (!x.label || !/^https:\/\//.test(x.url || "")) bad.push("notes refs 要有 label 和 https 網址");
  // Words in 「」 inside the key points are read as Scripture: they must be in the chapter, or carry a reference after them.
  const all = hay(verses.join(""));
  for (const k of n.key || []) for (const m of k.matchAll(/「([^」]{9,})」(（[^）]*\d[^）]*）)?/g)) if (!m[2] && !quoted(m[1], all)) bad.push(`notes key 引用的「${m[1].slice(0, 16)}…」不是這一章的和合本原文`);
  return bad;
}

const [cmd, ...args] = process.argv.slice(2);
if (cmd === "status") {
  const n = PLAN.filter(p => done(p.id)).length;
  console.log(`完成 ${n} / ${PLAN.length} 晚；進行中 ${Object.keys(claims).filter(id => !done(id)).length}；圖庫 ${CATALOG.filter(e => e.d).length} / ${CATALOG.length} 張有說明`);
  console.log(BOOKS.map(b => { const ids = PLAN.filter(p => parseId(p.id).book === b.key), k = ids.filter(p => done(p.id)).length; return k ? `${b.name} ${k}/${ids.length}` : null; }).filter(Boolean).join("、"));
} else if (cmd === "next") console.log(PLAN.filter(p => !done(p.id) && !claims[p.id]).slice(0, +(args[0] || 8)).map(p => p.id).join(" "));
else if (cmd === "claim") { for (const id of args) { parseId(id); claims[id] = Date.now(); } save(); console.log("claimed " + args.join(" ")); }
else if (cmd === "release") { for (const id of args) delete claims[id]; save(); console.log("released " + args.join(" ")); }
else if (cmd === "check") {
  let all = 0;
  for (const id of args) {
    const n = note(id), c = readComic(id), bad = [...(n ? checkNote(n, id) : ["沒有 notes/" + id + ".json"]), ...(c ? checkComic(c, id) : ["沒有 comics/" + id + ".json"])];
    if (c) { const use = usage(); for (const p of [...(c.panels || []), ...(c.gallery || [])]) if (p.img && use[p.img]?.length > 6) bad.push(`${p.img} 已經用了 ${use[p.img].length} 章，換一張`); }
    all += bad.length; console.log(id + (bad.length ? "\n  - " + bad.join("\n  - ") : " ok"));
  }
  process.exit(all ? 1 : 0);
} else if (cmd === "brief") {
  const id = args[0], i = at[id], p = PLAN[i], prev = PLAN[i - 1], { book, ch, range } = parseId(id), lo = range ? range[0] : 1, kind = kindOf(id), n = note(id), pn = prev && note(prev.id), use = usage();
  const before = PLAN.slice(0, i).filter(x => parseId(x.id).book === book).pop(), bn = before && before.id !== prev?.id ? note(before.id) : null;
  const pics = CATALOG.filter(e => e.ref === book + "-" + ch);
  const say = e => `${e.id}\t${e.o === "p" ? "直" : "橫"}\t焦點${e.pos || "50% 50%"}\t用過${use[e.id]?.length || 0}\t${e.d || e.f}`;
  console.log(`# ${refOf(id)}（${id}）　第 ${p.n} 晚 ${p.date}${p.feast ? "　節期：" + p.feast : ""}
建議文體：${kind}（可以改；選項 ${KINDS.join("／")}）　範例：comics/${SAMPLE[kind]}.json、notes/mrk-2.json
筆記：${n ? "已經有 notes/" + id + ".json，讀過就好，只修 check 指出的問題，不要重寫" : "還沒有，要寫 notes/" + id + ".json"}

## 前一晚
${prev ? refOf(prev.id) + (pn ? "「" + pn.title + "」" : "（還沒有筆記；不要編它的標題，照經文說就好）") : "這是第一晚"}${before && before.id !== prev?.id ? "\n這卷書上次讀到：" + refOf(before.id) + "（第 " + before.n + " 晚）" + (bn ? "「" + bn.title + "」" : "") : ""}${!before ? "\n這是第一次打開這卷書：前情提要要介紹作者、時代、為什麼寫" : ""}
下一晚：${PLAN[i + 1] ? refOf(PLAN[i + 1].id) : "讀完了"}

## 經文（和合本）
${chapterText(id).map((t, k) => lo + k + " " + t).join("\n")}

## 這一章的專屬圖（${pics.length} 張）
${pics.map(say).join("\n") || "沒有。用 node bible-reading/scripts/art.mjs search <字> 找可以借用的圖"}

## 參考
${refsFor(id, n?.refs).filter(r => !/搜尋/.test(r.label)).map(r => r.label + " " + r.url).join("\n")}`);
} else console.log("用法：flow.mjs status|next|claim|release|brief|check");
