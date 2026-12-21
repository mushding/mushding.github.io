// Build refs/videos.json from playlist listings piped on stdin ("<id>\t<title>" per line, from
//   yt-dlp --flat-playlist --print "%(id)s\t%(title)s" <playlist>)
// and attach the subtitle file in refs/transcripts/ ("<date> <id> <title>.<lang>.vtt") when there is one.
// Existing entries are kept; titles that don't parse to a passage are printed to check by hand.
import fs from "node:fs";
import path from "node:path";
import { BOOKS } from "./books.mjs";

const dir = new URL("../refs/", import.meta.url).pathname;
const out = path.join(dir, "videos.json");
const index = JSON.parse(fs.readFileSync(out, "utf8"));

// Longest names first so "約翰福音" wins over "約".
const names = BOOKS.flatMap(b => [[b.name, b.key], [b.abbr, b.key]]).sort((a, b) => b[0].length - a[0].length);
const esc = s => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
// "可 1:1-13", "馬可福音 2章23~3章19節", "詩篇 1篇 1~6節"
const C = "\\s*(?:[:：]|章|篇)\\s*";
const NAME = new RegExp(`(${names.map(n => esc(n[0])).join("|")})\\s*(\\d+)${C}(\\d+)節?(?:\\s*[-–—~～至]\\s*(?:(\\d+)${C})?(\\d+))?`);
const KEY = Object.fromEntries(names);

export function parseTitle(title) {
  const m = NAME.exec(title);
  if (!m) return null;
  const [, n, c1, v1, c2, v2] = m;
  return { book: KEY[n], from: [+c1, +v1], to: [+(c2 || c1), +(v2 || v1)] };
}

const subs = new Map();
for (const f of fs.readdirSync(path.join(dir, "transcripts")).filter(f => f.endsWith(".vtt")).sort()) {
  const m = /^(\d{8}) (\S{11}) .*\.([\w-]+)\.vtt$/.exec(f);
  if (m && (!subs.has(m[2]) || /^zh-(TW|Hant)$/.test(m[3]))) subs.set(m[2], { f, date: m[1] });
}

const byId = new Map(index.videos.map(v => [v.id, v]));
const bad = [];
const input = process.stdin.isTTY ? "" : fs.readFileSync("/dev/stdin", "utf8");
for (const line of input.split("\n").filter(Boolean)) {
  const [id, title] = line.split("\t");
  const p = parseTitle(title);
  if (!p) { bad.push(line); continue; }
  // ponytail: date from the title's YYMMDD prefix (a few titles have typos); the subtitle file's upload date wins when present
  const d = /^\d\d(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])(?!\d)/.exec(title)?.[0];
  byId.set(id, { id, url: `https://www.youtube.com/watch?v=${id}`, date: d ? `20${d.slice(0, 2)}-${d.slice(2, 4)}-${d.slice(4)}` : null, title, ...p, transcript: null });
}
for (const v of byId.values()) {
  const s = subs.get(v.id);
  v.transcript = s?.f ?? null;
  if (s) v.date = `${s.date.slice(0, 4)}-${s.date.slice(4, 6)}-${s.date.slice(6)}`;
}

index.videos = [...byId.values()].sort((a, b) => a.book.localeCompare(b.book) || a.from[0] - b.from[0] || a.from[1] - b.from[1]);
fs.writeFileSync(out, JSON.stringify(index, null, 2) + "\n");
console.log(`videos: ${index.videos.length} indexed, ${index.videos.filter(v => v.transcript).length} with transcript, ${bad.length} unparsed`);
for (const l of bad) console.log("  ? " + l);

if (process.argv.includes("--test")) {
  const t = (s, e) => console.assert(JSON.stringify(parseTitle(s)) === JSON.stringify(e), s, parseTitle(s));
  t("出埃及記 7:1–13", { book: "exo", from: [7, 1], to: [7, 13] });
  t("出8:1-19", { book: "exo", from: [8, 1], to: [8, 19] });
  t("可 1:1-13", { book: "mrk", from: [1, 1], to: [1, 13] });
  t("約翰福音 3:16-4:2", { book: "jhn", from: [3, 16], to: [4, 2] });
  t("230209 馬可福音 2章23~3章19節 人不是為安息日設立的", { book: "mrk", from: [2, 23], to: [3, 19] });
  t("241231 詩篇 1篇 1~6節 惟喜愛律法", { book: "psa", from: [1, 1], to: [1, 6] });
  t("230211 馬可福音 4章1～20節 落在好土裡的", { book: "mrk", from: [4, 1], to: [4, 20] });
  t("無經文", null);
}
