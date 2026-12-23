// The 參考資料 links of one night: the talks that cover the chapter (refs/videos.json), then the sources in refs/sources.json,
// which hold for every chapter by a URL template. Links written in the notes come first.
import { readFileSync, existsSync } from "node:fs";
import { BOOK, parseId } from "./books.mjs";
const here = p => new URL("../" + p, import.meta.url);
const read = p => existsSync(here(p)) ? JSON.parse(readFileSync(here(p), "utf8")) : null;
const VIDEOS = read("refs/videos.json")?.videos || [], SRC = read("refs/sources.json") || [];

export function videosFor(id) {
  const { book, ch, range } = parseId(id);
  return VIDEOS.filter(v => v.book === book && v.from[0] <= ch && ch <= v.to[0] && (!range || !((v.to[0] === ch && v.to[1] < range[0]) || (v.from[0] === ch && v.from[1] > range[1]))));
}
export function refsFor(id, own = []) {
  const { book, ch } = parseId(id), b = BOOK[book], out = own.map(r => ({ kind: /youtu\.?be/.test(r.url) ? "影片" : "註釋", ...r })), has = new Set(own.map(r => r.url));
  for (const v of videosFor(id)) if (!has.has(v.url)) out.push({ kind: "影片", label: `淡江教會研經釋義：${b.abbr} ${v.from.join(":")}–${v.to[0] === v.from[0] ? v.to[1] : v.to.join(":")}`, url: v.url });
  for (const s of SRC) {
    const m = s.map?.[book], vals = { ch, name: b.name, abbr: encodeURIComponent(b.abbr), ...m, chPad: String(ch).padStart(m?.pad || 1, "0") };
    const url = s.urls ? s.parts?.[book]?.find(p => p.from <= ch && ch <= p.to)?.url || s.urls[book] : s.map && !m ? null : s.template.replace(/\{(\w+)\}/g, (_, k) => vals[k]);
    if (url) out.push({ kind: s.kind, label: s.label.replace("{name}", b.name).replace("{ch}", ch), url });
  }
  return out;
}
