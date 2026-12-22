// Downloads the 和合本 (Chinese Union Version, 1919, traditional, 神版; public domain) and writes source/bible/text/<key>.json:
// an array of chapters, each an array of verses. Source: github.com/seven1m/open-bibles, chi-cuv.usfx.xml ("Public Domain").
// Until 2026-12-23 the text came from scrollmapper's ChiUn, which turned out to be the 1988 新標點和合本 (泰爾, 塞魯士), not a free one.
// Run: node bible-reading/scripts/text.mjs
import { writeFileSync, readFileSync, mkdirSync } from "node:fs";
import { BOOKS } from "./books.mjs";

const URL_ = "https://raw.githubusercontent.com/seven1m/open-bibles/master/chi-cuv.usfx.xml";
const site = p => new URL("../../source/bible/" + p, import.meta.url);
const res = await fetch(URL_);
if (!res.ok) throw new Error("text: HTTP " + res.status);
const xml = await res.text();
const books = [...xml.matchAll(/<book id="(\w+)">([\s\S]*?)<\/book>/g)];
if (books.length !== 66) throw new Error("text: " + books.length + " books");
const { fix } = JSON.parse(readFileSync(new URL("../data/text-fix.json", import.meta.url), "utf8")); // typos in the download, checked against two other editions
mkdirSync(site("text/"), { recursive: true });
const gaps = [];
BOOKS.forEach((b, i) => {
  const chapters = books[i][2].split(/<c id="\d+"\s*\/>/).slice(1).map((c, k) => {
    const out = [];
    for (const m of c.matchAll(/<v id="(\d+)"\s*\/>([\s\S]*?)(?=<v id=|$)/g)) out[m[1] - 1] = m[2].replace(/<[^>]+>/g, "").replace(/\s+/g, "").trim();
    for (let v = 0; v < out.length; v++) if (!out[v]) gaps.push([b.key, k + 1, v + 1]);
    return out;
  });
  if (chapters.length !== b.chapters) throw new Error(`text: ${b.key} has ${chapters.length} chapters`);
  // This file puts John 7:53 at the head of 8:1.
  if (b.key === "jhn") { if (!chapters[6][52]) { chapters[6][52] = "於是各人都回家去了；"; chapters[7][0] = chapters[7][0].replace(/^於是各人都回家去了；?/, ""); } }
  if (b.key === "1ch" && chapters[20].length === 31) chapters[21].unshift(chapters[20].pop()); // everybody else counts 21:31 as 22:1
  for (const [k, [from, to]] of Object.entries(fix)) { const m = /^(\w+)-(\d+):(\d+)$/.exec(k); if (m[1] === b.key) chapters[m[2] - 1][m[3] - 1] = chapters[m[2] - 1][m[3] - 1].replaceAll(from, to); }
  writeFileSync(site("text/" + b.key + ".json"), JSON.stringify(chapters));
});
console.log("text: 66 books" + (gaps.length ? "; empty: " + gaps.map(g => g.join(":")).join(" ") : ""));
