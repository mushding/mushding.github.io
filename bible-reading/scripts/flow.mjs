// The production line: one chapter, one agent, one fixed set of files.
//   node scripts/flow.mjs status               how many nights are done, by book
//   node scripts/flow.mjs next 8               the next nights that miss a note or a comic, in reading order (skips claimed ones)
//   node scripts/flow.mjs claim gen-1 gen-2    mark them as being worked on (work/claims.json, not in git)
//   node scripts/flow.mjs brief gen-1          everything the agent of that chapter needs, in one read
//   node scripts/flow.mjs check gen-1          the finished files against every rule; must print ok
//   node scripts/flow.mjs release gen-1        give a claim back
// The regen loop: nothing that failed is forgotten. regen.json (in git) keeps every failure, its reason and how it ended.
//   node scripts/flow.mjs wave 30              claims and prints the next chapters: failed ones first, then new ones
//   node scripts/flow.mjs reap                 after a wave: checks every claimed chapter; ok ones close, bad ones are logged and queued again
//   node scripts/flow.mjs reap --cut "why"     the same after an outage (usage limit, no free agent): logged, queued again, but not counted as one of the 3 tries
//   node scripts/flow.mjs redo gen-19 "why"    sends a chapter back by hand (an agent that never started, a picture that does not fit)
//   node scripts/flow.mjs toreview 20          finished chapters that nobody has looked at yet (review-brief.md), in reading order
//   node scripts/flow.mjs seen gen-1 gen-2     these were looked at with real pictures (reviewed.json, in git)
//   node scripts/flow.mjs failures             the log: what waits, what was fixed, what is stuck after 3 tries
import { readFileSync, readdirSync, writeFileSync, existsSync, mkdirSync, statSync } from "node:fs";
import { BOOKS, BOOK, parseId, refOf } from "./books.mjs";
import { CATALOG, ART, usage, sameAs, BAN, ownOf, borrowed } from "./art.mjs";
import { checkComic, readComic, chapterText, KINDS, hay, quoted } from "./comic.mjs";
import { refsFor } from "./refs.mjs";

const here = p => new URL("../" + p, import.meta.url), json = p => JSON.parse(readFileSync(here(p), "utf8"));
const PLAN = json("data/plan.json"), at = Object.fromEntries(PLAN.map((p, i) => [p.id, i]));
const note = id => existsSync(here(`notes/${id}.json`)) ? json(`notes/${id}.json`) : null;
const done = id => !!note(id) && existsSync(here(`comics/${id}.json`));
const CLAIMS = here("work/claims.json"), claims = existsSync(CLAIMS) ? JSON.parse(readFileSync(CLAIMS, "utf8")) : {};
const save = () => { mkdirSync(here("work/"), { recursive: true }); writeFileSync(CLAIMS, JSON.stringify(claims)); };
const len = s => [...s].length;
const REGEN = here("regen.json"), regen = existsSync(REGEN) ? JSON.parse(readFileSync(REGEN, "utf8")) : {}, TRIES = 3;
const SEEN = here("reviewed.json"), seen = existsSync(SEEN) ? JSON.parse(readFileSync(SEEN, "utf8")) : {};
const saveRegen = () => writeFileSync(REGEN, "{\n" + Object.entries(regen).map(([k, v]) => `  ${JSON.stringify(k)}: ${JSON.stringify(v)}`).join(",\n") + "\n}\n");
const stamp = () => new Date(Date.now() + 8 * 3600e3).toISOString().slice(0, 16).replace("T", " "); // Asia/Taipei
function fail(id, why, cut) { const r = regen[id] ??= { state: "redo", log: [] }; r.log.push({ at: stamp(), why, ...(cut ? { cut: true } : {}) }); if (seen[id]) { delete seen[id]; writeFileSync(SEEN, JSON.stringify(seen, null, 0) + "\n"); } r.since = Date.now(); r.state = r.log.filter(x => !x.cut).length > TRIES ? "stuck" : "redo"; delete claims[id]; }
const changed = id => Math.max(...["notes", "comics"].map(d => { const f = here(`${d}/${id}.json`); return existsSync(f) ? statSync(f).mtimeMs : 0; }));
const queue = () => Object.keys(regen).filter(id => regen[id].state === "redo" && !claims[id]).sort((a, b) => at[a] - at[b]);
const fresh = () => PLAN.map(p => p.id).filter(id => !done(id) && !claims[id] && !regen[id]);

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

let QS; // every night and its question
function checkNote(n, id) {
  const bad = [], verses = chapterText(id), { range } = parseId(id), lo = range ? range[0] : 1, hi = range ? range[1] : verses.length;
  if (n.id !== id) bad.push("notes id 不對");
  for (const [k, a, b] of [["title", 2, 12], ["pre", 50, 200], ["q", 10, 60], ["p", 15, 140]]) { const l = len(n[k] || ""); if (l < a || l > b) bad.push(`notes ${k} 要 ${a}–${b} 字，現在 ${l}`); }
  if (!Array.isArray(n.key) || n.key.length < 2 || n.key.length > 4) bad.push("notes key 要 2–4 段");
  for (const k of n.key || []) { const m = /^(\d+)(?:[–-](\d+))?\s*節：/.exec(k); if (!m) bad.push(`notes key 要用「a–b 節：」開頭：${k.slice(0, 12)}`); else if (+m[1] < lo || +(m[2] || m[1]) > hi) bad.push(`notes key 節數超出 ${lo}–${hi}`); if (len(k) > 190) bad.push("notes key 一段最多 190 字"); }
  if (!Array.isArray(n.r) || n.r.length < 1 || n.r.length > 3) bad.push("notes r 要 1–3 題");
  const twin = (QS ??= readdirSync(here("notes")).filter(f => f.endsWith(".json")).map(f => { try { const x = JSON.parse(readFileSync(here("notes/" + f), "utf8")); return [x.id, x.q]; } catch { return []; } })).find(([k, q]) => k !== id && q === n.q);
  if (twin) bad.push(`notes q 跟 ${twin[0]} 一模一樣，是通用句；改成只有這一章才問得出來的問題（順便看 pre 有沒有從上一晚接起、r 和 refs 夠不夠具體）`);
  if (!Array.isArray(n.refs)) bad.push("notes 要有 refs（可以是空的 []）");
  for (const x of n.refs || []) if (!x.label || !/^https:\/\//.test(x.url || "")) bad.push("notes refs 要有 label 和 https 網址");
  // Words in 「」 inside the key points are read as Scripture: they must be in the chapter, or carry a reference after them.
  const all = hay(verses.join(""));
  for (const k of n.key || []) for (const m of k.matchAll(/「([^」]{9,})」(（[^）]*\d[^）]*）)?/g)) if (!m[2] && !quoted(m[1], all)) bad.push(`notes key 引用的「${m[1].slice(0, 16)}…」不是這一章的和合本原文`);
  return bad;
}

function problems(id, back = false) {
  const n = note(id), c = readComic(id), bad = [...(n ? checkNote(n, id) : ["沒有 notes/" + id + ".json"]), ...(c ? checkComic(c, id) : ["沒有 comics/" + id + ".json"])];
  if (c) { const use = usage(); for (const p of [...(c.panels || []), ...(c.gallery || [])]) if (p.img && !ownOf(p.img, id) && borrowed(p.img, use[p.img]) > 6) bad.push(`${p.img} 已經借給 ${borrowed(p.img, use[p.img])} 章，換一張`); }
  for (const p of [...(c?.panels || []), ...(c?.gallery || [])]) if (BAN[p.img]) bad.push(`${p.img} 不能用（${BAN[p.img]}），換一張`);
  const NAMES = { 西奈: "西乃", 泰爾: "推羅", 塞魯士: "古列", 約旦: "約但", 凱撒利亞: "該撒利亞", 大馬士革: "大馬色", 亞細亞: "亞西亞" }, words = JSON.stringify([n && { ...n, refs: [] }, c]);
  for (const [a, b] of Object.entries(NAMES)) if (words.includes(a)) bad.push(`「${a}」要照 1919 和合本寫「${b}」`);
  // Rules that the reviewers taught us. They hold until somebody has looked at the picture: `"ok": true` on the panel says so.
  if (c && !seen[id]) {
    const pos = Object.fromEntries(CATALOG.map(e => [e.id, e.pos || "50% 50%"])), near = {};
    // Five nights back; and five nights on as well while an agent works, because its neighbours are being drawn at the same moment.
    for (let d = 1; d <= 5; d++) for (const o of back ? [-d] : [-d, d]) { const q = PLAN[at[id] + o]?.id, k = q && readComic(q); for (const x of k?.panels || []) if (x.img) near[sameAs(x.img)] ??= q; }
    (c.panels || []).forEach((p, i) => {
      if (/[：:]\s*$/.test(p.cap || "")) bad.push(`第 ${i + 1} 格：旁白用「：」收尾會懸空（引句在旁白上面），改寫結尾`);
      if (!p.img || p.ok) return;
      if (/^(耶和華|神|主)$/.test(p.say?.who || "") && (/老人|白鬍|白髮|老者/.test(ART[p.img]?.d || "") || (/撒母耳/.test(ART[p.img]?.d || "") && /^1sa-(?:[89]|1\d)$/.test(ART[p.img]?.ref || "")))) bad.push(`第 ${i + 1} 格：圖裡有白鬍子老人，「${p.say.who}」的對話框會像把神畫成老人，改用 quote`);
      const d = ART[p.img]?.d || "";
      if (d.includes("慎用") && !/耶穌|十字架/.test(d) && /屍|血|的頭|殺|打死|死了|吊死|刺|砍/.test(d)) bad.push(`第 ${i + 1} 格：${p.img} 太血腥，睡前不放；換一張事前或事後的圖，血腥的事用旁白輕輕帶過`);
      if ((ART[p.img]?.d || "").includes("長條圖")) bad.push(`第 ${i + 1} 格：${p.img} 是長條圖，裁成格子會糊，換一張`);
      const x = parseInt(pos[p.img]);
      if (p.say && p.say.at !== "c" && x > 34 && x < 66) bad.push(`第 ${i + 1} 格：${p.img} 的焦點在中間（${x}%），尖角會指到旁邊的人，say.at 改成 "c"（沒有尖角，只有名字）`);
      else if (p.say && p.say.at !== "c" && p.say.at !== (x <= 34 ? "l" : "r")) bad.push(`第 ${i + 1} 格：${p.img} 的焦點在 ${x}%，say.at 要寫 ${x <= 34 ? "l" : "r"}`);
      const q = near[sameAs(p.img)]; if (q) bad.push(`第 ${i + 1} 格：${p.img} 在相近的晚上（${q}）用過了，換一張`);
    });
  }
  return bad;
}

const [cmd, ...args] = process.argv.slice(2);
if (cmd === "speech") { // every quotation that is set as a heading, with its picture: which of them does somebody in the picture say?
  for (const id of args) (readComic(id)?.panels || []).forEach((p, i) => { if (p.quote && p.img) console.log(`${id}#${i + 1}\t「${p.quote}」${p.ref ? "（" + p.ref + "）" : ""}\t旁白：${p.cap}\t圖：${ART[p.img]?.d}`); });
  process.exit(0);
}
if (cmd === "speak") { // speak map.json: {"exo-5#2": "法老"} turns those headings into speech bubbles with a name
  const map = JSON.parse(readFileSync(args[0], "utf8")); let n = 0;
  for (const [k, who] of Object.entries(map)) { const [id, no] = k.split("#"), f = here(`comics/${id}.json`), c = readComic(id), p = c?.panels[no - 1]; if (!p?.quote || !p.img || p.say || !who || len(who) > 8) { console.log("skip " + k); continue; } p.say = { who, t: p.quote, at: "c" }; delete p.quote; writeFileSync(f, "{\n" + Object.entries(c).map(([a, v]) => Array.isArray(v) && v.length ? `  ${JSON.stringify(a)}: [\n${v.map(x => "    " + JSON.stringify(x)).join(",\n")}\n  ]` : `  ${JSON.stringify(a)}: ${JSON.stringify(v)}`).join(",\n") + "\n}\n"); n++; }
  console.log(n + " bubbles"); process.exit(0);
}
if (cmd === "status") {
  const n = PLAN.filter(p => done(p.id)).length;
  console.log(`完成 ${n} / ${PLAN.length} 晚；進行中 ${Object.keys(claims).filter(id => !done(id)).length}；圖庫 ${CATALOG.filter(e => e.d).length} / ${CATALOG.length} 張有說明；排隊重做 ${queue().length}；看過圖 ${Object.keys(seen).length}；卡住 ${Object.values(regen).filter(r => r.state === "stuck").length}`);
  console.log(BOOKS.map(b => { const ids = PLAN.filter(p => parseId(p.id).book === b.key), k = ids.filter(p => done(p.id)).length; return k ? `${b.name} ${k}/${ids.length}` : null; }).filter(Boolean).join("、"));
} else if (cmd === "next") console.log(PLAN.filter(p => !done(p.id) && !claims[p.id]).slice(0, +(args[0] || 8)).map(p => p.id).join(" "));
else if (cmd === "toreview") console.log(PLAN.map(p => p.id).filter(id => done(id) && !claims[id] && !seen[id] && regen[id]?.state !== "redo").slice(0, +(args[0] || 20)).join(" "));
else if (cmd === "seen") { for (const id of args) { parseId(id); seen[id] = stamp().slice(0, 10); } writeFileSync(SEEN, JSON.stringify(seen) + "\n"); console.log("reviewed " + Object.keys(seen).length); }
else if (cmd === "wave") {
  const ids = [...queue(), ...fresh()].slice(0, +(args[0] || 20));
  for (const id of ids) claims[id] = Date.now(); save(); console.log(ids.join(" "));
} else if (cmd === "reap") {
  const cut = args[0] === "--cut" ? args.splice(0, 2)[1] || "中斷" : null;
  const ids = args.length ? args : Object.keys(claims), good = [], bad = [];
  for (const id of ids) {
    const r = regen[id]; let why; try { why = problems(id, true); } catch (e) { why = ["檔案壞了：" + e.message]; }
    if (!why.length && r?.state === "redo" && changed(id) < r.since) why = ["重做後檔案沒有變：" + r.log.at(-1).why];
    if (why.length) { fail(id, (cut ? cut + "：" : "") + why.join("；"), !!cut); bad.push(id); } else { good.push(id); delete claims[id]; if (r) { r.state = "fixed"; r.fixed = stamp(); delete r.since; } }
  }
  save(); saveRegen(); console.log(`ok ${good.length}；要重做 ${bad.length}${bad.map(id => "\n  - " + id + "：" + regen[id].log.at(-1).why.slice(0, 160)).join("")}`);
} else if (cmd === "redo") { parseId(args[0]); fail(args[0], args.slice(1).join(" ") || "沒有寫原因"); save(); saveRegen(); console.log("queued " + args[0]); }
else if (cmd === "failures") {
  for (const [state, t] of [["stuck", "試了 " + TRIES + " 次還不行，要人看"], ["redo", "排隊重做"], ["fixed", "已經修好"]]) { const l = Object.entries(regen).filter(([, r]) => r.state === state); console.log(`${t}：${l.length}${l.map(([id, r]) => `\n  - ${id}（失敗 ${r.log.length} 次）${r.log.at(-1).at} ${r.log.at(-1).why.slice(0, 160)}`).join("")}`); }
} else if (cmd === "claim") { for (const id of args) { parseId(id); claims[id] = Date.now(); } save(); console.log("claimed " + args.join(" ")); }
else if (cmd === "release") { for (const id of args) delete claims[id]; save(); console.log("released " + args.join(" ")); }
else if (cmd === "check") {
  let all = 0;
  for (const id of args) {
    const bad = problems(id);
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
${regen[id]?.state === "redo" ? "**這一章上次沒有過：" + regen[id].log.at(-1).why + "。這次一定要處理這一點。**\n" : ""}筆記：${n ? "已經有 notes/" + id + ".json，讀過就好，只修 check 指出的問題，不要重寫" : "還沒有，要寫 notes/" + id + ".json"}

## 前一晚
${prev ? refOf(prev.id) + (pn ? "「" + pn.title + "」" : "（還沒有筆記；不要編它的標題，照經文說就好）") : "這是第一晚"}${before && before.id !== prev?.id ? "\n這卷書上次讀到：" + refOf(before.id) + "（第 " + before.n + " 晚）" + (bn ? "「" + bn.title + "」" : "") : ""}${!before ? "\n這是第一次打開這卷書：前情提要要介紹作者、時代、為什麼寫" : ""}
下一晚：${PLAN[i + 1] ? refOf(PLAN[i + 1].id) : "讀完了"}

## 經文（和合本）
${chapterText(id).map((t, k) => lo + k + " " + t).join("\n")}

## 這一章的專屬圖（${pics.length} 張）
${pics.map(say).join("\n") || "沒有。用 node bible-reading/scripts/art.mjs search <字> 找可以借用的圖"}

## 參考
${refsFor(id, n?.refs).filter(r => !/搜尋/.test(r.label)).map(r => r.label + " " + r.url).join("\n")}`);
} else console.log("用法：flow.mjs status|next|wave|reap|redo|failures|claim|release|brief|check");
