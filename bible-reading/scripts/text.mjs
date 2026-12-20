// Downloads 和合本 (繁體, 神版, public domain) once and writes one file per book:
// source/bible/text/<key>.json = [[verse 1, verse 2, ...], ...] (chapter 1 first).
// Source: scrollmapper/bible_databases, translation "ChiUn".
// Run: node bible-reading/scripts/text.mjs   (needs network to raw.githubusercontent.com)
import { mkdirSync, writeFileSync } from "node:fs";
import { BOOKS } from "./books.mjs";

const URL_ = "https://raw.githubusercontent.com/scrollmapper/bible_databases/master/formats/json/ChiUn.json";
const res = await fetch(URL_);
if (!res.ok) throw new Error("download failed: " + res.status);
const src = await res.json();
if (src.books.length !== 66) throw new Error("expected 66 books, got " + src.books.length);

const dir = new URL("../../source/bible/text/", import.meta.url);
mkdirSync(dir, { recursive: true });
src.books.forEach((b, i) => {
  const key = BOOKS[i].key;
  if (b.chapters.length !== BOOKS[i].chapters) throw new Error(`${key}: ${b.chapters.length} chapters`);
  // The source puts spaces between words; Chinese text reads without them.
  const chapters = b.chapters.map(c => c.verses.map(v => v.text.replace(/\s+/g, "")));
  // The source leaves John 7:53 empty and puts its words at the head of 8:1.
  if (key === "jhn" && !chapters[6][52] && chapters[7][0].startsWith("於是各人都回家去了；")) {
    chapters[6][52] = "於是各人都回家去了。";
    chapters[7][0] = chapters[7][0].slice("於是各人都回家去了；".length);
  }
  writeFileSync(new URL(key + ".json", dir), JSON.stringify(chapters));
});
console.log("text: wrote 66 books");
