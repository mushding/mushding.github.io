// Writes the plan into widget/widget.js, between "// PLAN:BEGIN" and "// PLAN:END".
// The widget keeps the order itself, so it works offline; it fetches only the
// 默想問題 (q.json) from the site. After this, publish the widget with the
// android-widget-builder skill (see .claude/skills/bible-reading/SKILL.md).
// Run: node bible-reading/scripts/widget.mjs
import { readFileSync, writeFileSync } from "node:fs";
import { BOOKS, parseId } from "./books.mjs";

// Runs of chapters: "mrk:1-4 luk:2a@聖誕節 mrk:5-16 psa:90@新年 ..."
export function encodePlan(plan) {
  const runs = [];
  for (const p of plan) {
    const { book, ch } = parseId(p.id), half = /[ab]$/.test(p.id) ? p.id.at(-1) : "";
    const last = runs.at(-1);
    if (!half && !p.feast && last && !last.half && !last.feast && last.book === book && last.to === ch - 1) last.to = ch;
    else runs.push({ book, from: ch, to: ch, half, feast: p.feast || "" });
  }
  const seq = runs.map(r => `${r.book}:${r.from}${r.half}${r.to > r.from ? "-" + r.to : ""}${r.feast ? "@" + r.feast : ""}`);
  const lines = [];
  for (let i = 0; i < seq.length; i += 12) lines.push('  "' + seq.slice(i, i + 12).join(" ") + '",');
  const names = BOOKS.map(b => `${b.key}:${b.name}`).join(" ");
  return `const NAMES = Object.fromEntries("${names}".split(" ").map(x => x.split(":")));\nconst SEQ = [\n${lines.join("\n")}\n].join(" ");`;
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const plan = JSON.parse(readFileSync(new URL("../data/plan.json", import.meta.url), "utf8"));
  const file = new URL("../widget/widget.js", import.meta.url);
  const src = readFileSync(file, "utf8");
  const out = src.replace(/(\/\/ PLAN:BEGIN\n)[\s\S]*?(\/\/ PLAN:END)/, (_, a, b) => a + encodePlan(plan) + "\n" + b);
  if (out === src && !src.includes("// PLAN:BEGIN")) throw new Error("widget.js has no PLAN markers");
  writeFileSync(file, out);
  console.log("widget: plan written into widget/widget.js");
}
