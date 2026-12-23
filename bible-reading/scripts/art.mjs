// The picture library: art/catalog.json. Every picture is on Wikimedia Commons; the page links to it there.
//   node scripts/art.mjs search 摩西 杖 [--for exo-4] [--set sw] [--n 30]   find pictures by words in the description
//   node scripts/art.mjs chapter mrk-2                                     pictures drawn for this chapter
//   node scripts/art.mjs show sw/luk-5-3 sc/021                            one line each, with where they are used
//   node scripts/art.mjs merge                                             put art/parts/*.tsv (id, 橫/直, 焦點, 說明) into the catalogue
//   node scripts/art.mjs used                                              pictures used most often in the comics
// Also exports urlOf(entry, width), pageOf(entry), CATALOG for build.mjs and check.mjs.
import { readFileSync, writeFileSync, readdirSync, existsSync } from "node:fs";
import { createHash } from "node:crypto";
import { fileURLToPath } from "node:url";

const here = p => new URL("../" + p, import.meta.url);
export const CATALOG = existsSync(here("art/catalog.json")) ? JSON.parse(readFileSync(here("art/catalog.json"), "utf8")) : [];
export const SOURCES = JSON.parse(readFileSync(here("art/sources.json"), "utf8"));
export const ART = Object.fromEntries(CATALOG.map(e => [e.id, e]));

// The same drawing sometimes hangs in the library under two names. art/same.json: name → the first name (found by comparing the pictures themselves).
const SAME = existsSync(here("art/same.json")) ? JSON.parse(readFileSync(here("art/same.json"), "utf8")) : {};
export const sameAs = id => SAME[id] || id;
// Pictures that must not be used (broken, or God drawn as a man). art/ban.json: id → why. Searches leave them out, flow.mjs refuses them.
export const BAN = existsSync(here("art/ban.json")) ? JSON.parse(readFileSync(here("art/ban.json"), "utf8")) : {};

// Commons keeps a file under the first letters of the md5 of its name. Small originals are linked as they are.
export function urlOf(e, width = 960) {
  const name = e.f.replace(/ /g, "_"), h = createHash("md5").update(name).digest("hex"), dir = h[0] + "/" + h.slice(0, 2) + "/";
  const enc = encodeURIComponent(name).replace(/%2C/g, ",").replace(/%3A/g, ":").replace(/'/g, "%27").replace(/!/g, "%21").replace(/\(/g, "%28").replace(/\)/g, "%29");
  const base = "https://upload.wikimedia.org/wikipedia/commons/";
  return e.small && width > 500 ? base + dir + enc : base + "thumb/" + dir + enc + "/" + width + "px-" + enc;
}
export const pageOf = e => "https://commons.wikimedia.org/wiki/File:" + encodeURIComponent(e.f.replace(/ /g, "_"));

// Which chapters use each picture (comic panels and gallery).
// How many other chapters borrow a picture. The chapter that the picture was drawn for does not count: it may always use its own.
export const ownOf = (img, id) => !!ART[img]?.ref && id.replace(/[a-z]$/, "") === ART[img].ref;
export const borrowed = (img, ids = []) => ids.filter(i => !ownOf(img, i)).length;
export function usage() {
  const use = {};
  for (const f of existsSync(here("comics")) ? readdirSync(here("comics")).filter(f => f.endsWith(".json")) : []) {
    let c; try { c = JSON.parse(readFileSync(here("comics/" + f), "utf8")); } catch { continue; }
    for (const x of [...(c.panels || []), ...(c.gallery || [])]) if (x.img) (use[x.img] ??= []).push(c.id);
  }
  return use;
}
const line = (e, use) => `${e.id}\t${e.ref || "-"}\t${e.o === "p" ? "直" : "橫"}\t焦點${e.pos || "50% 50%"}\t用過${(use[e.id] || []).length}次${use[e.id] ? "（" + use[e.id].slice(-4).join(",") + "）" : ""}\t${e.d || "（未描述）" + e.f}`;

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const [cmd, ...rest] = process.argv.slice(2), opt = {}, words = [];
  for (let i = 0; i < rest.length; i++) rest[i].startsWith("--") ? (opt[rest[i].slice(2)] = rest[++i]) : words.push(rest[i]);
  const use = usage(), max = +(opt.n || 30);
  if (cmd === "search") {
    const hit = CATALOG.filter(e => !BAN[e.id]).filter(e => !opt.set || e.set === opt.set).map(e => ({ e, s: words.reduce((a, w) => a + ((e.d || "").includes(w) ? 2 : 0) + ((e.ref || "").startsWith(w) ? 2 : 0) + (e.f.includes(w) ? 1 : 0), 0) })).filter(x => x.s > 0);
    hit.sort((a, b) => b.s - a.s || (use[a.e.id]?.length || 0) - (use[b.e.id]?.length || 0));
    console.log(hit.slice(0, max).map(x => line(x.e, use)).join("\n") || "沒有符合的圖");
    if (hit.length > max) console.log(`… 另外還有 ${hit.length - max} 張，加字縮小範圍或用 --n`);
  } else if (cmd === "chapter") console.log(CATALOG.filter(e => e.ref === words[0] && !BAN[e.id]).map(e => line(e, use)).join("\n") || "這一章沒有專屬的圖");
  else if (cmd === "show") for (const w of words) console.log(ART[w] ? line(ART[w], use) + "\n  " + pageOf(ART[w]) : w + " 不存在");
  else if (cmd === "list") console.log(CATALOG.filter(e => e.set === opt.set).slice(+(opt.from || 0)).slice(0, +(opt.n || 24)).map(e => `${e.id}\t${e.ref || "-"}\t${e.f.replace(/ • .*| \(Bible Illus.*|Brooklyn Museum - | - James Tissot.*|Schnorr von .*1860 /g, "").slice(0, 110)}`).join("\n"));
  else if (cmd === "used") console.log(Object.entries(use).sort((a, b) => b[1].length - a[1].length).slice(0, max).map(([k, v]) => v.length + "\t" + k + "\t" + v.join(",")).join("\n"));
  else if (cmd === "merge") {
    let n = 0; const bad = [];
    for (const f of readdirSync(here("art/parts")).filter(f => f.endsWith(".tsv")).sort()) for (const l of readFileSync(here("art/parts/" + f), "utf8").split("\n")) {
      if (!l.trim()) continue;
      const [id, o, pos, d, ref] = l.split("\t").map(x => x.trim()), e = ART[id];
      if (!e || !/^[橫直]$/.test(o) || !/^\d+% \d+%$/.test(pos) || !d) { bad.push(f + ": " + l.slice(0, 60)); continue; }
      e.d = d; if (o === "直") e.o = "p"; else delete e.o; if (pos !== "50% 50%") e.pos = pos; else delete e.pos; if (ref && !e.ref) e.ref = ref; n++;
    }
    for (const [id, ref] of Object.entries(JSON.parse(readFileSync(here("art/fix.json"), "utf8")))) if (ART[id]) ART[id].ref = ref;
    writeFileSync(here("art/catalog.json"), "[\n" + CATALOG.map(e => JSON.stringify(e)).join(",\n") + "\n]\n");
    console.log(`merge: ${n} 行，${CATALOG.filter(e => e.d).length} / ${CATALOG.length} 張有說明` + (bad.length ? "\n壞掉的行：\n" + bad.slice(0, 20).join("\n") : ""));
  } else console.log("用法：art.mjs search|chapter|show|used|merge …");
}
