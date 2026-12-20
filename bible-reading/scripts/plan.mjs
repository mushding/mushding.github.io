// Builds data/plan.json: one chapter a night from START, every chapter exactly once.
// Old Testament in historical order, New Testament books woven in between,
// festival readings pinned to their dates (and skipped in the main line).
// Run: node bible-reading/scripts/plan.mjs
import { writeFileSync } from "node:fs";
import { BOOKS, BOOK, SPLITS } from "./books.mjs";

export const START = "2026-12-21";

const r = (book, a = 1, b = BOOK[book].chapters) => Array.from({ length: b - a + 1 }, (_, i) => `${book}-${a + i}`);

// THE MAIN LINE. Edit here to change the order; every chapter must appear once.
export const MAIN = [
  ...r("mrk"), ...r("gen", 1, 11), ...r("jas"), ...r("job", 1, 21), ...r("1th"), ...r("job", 22, 42), ...r("gen", 12, 50),
  ...r("mat"), ...r("exo"), ...r("gal"), ...r("lev"), ...r("2th"), ...r("num"), ...r("1co"), ...r("deu"), ...r("jos"),
  ...r("2co"), ...r("jdg"), ...r("rut"), ...r("rom"), ...r("1sa"), ...r("1ch", 1, 10),
  ...r("luk"),
  ...r("2sa", 1, 10), ...r("1ch", 11, 20), ...r("psa", 1, 41), ...r("act"), ...r("2sa", 11, 24), ...r("psa", 42, 72), ...r("1ch", 21, 29),
  ...r("eph"), ...r("1ki", 1, 11), ...r("2ch", 1, 9), ...r("col"), ...r("phm"), ...r("pro"), ...r("php"), ...r("sng"), ...r("ecc"),
  ...r("psa", 73, 89), ...r("1ti"), ...r("tit"), ...r("1ki", 12, 22), ...r("2ch", 10, 20), ...r("1pe"),
  ...r("2ki", 1, 14), ...r("2ch", 21, 25), ...r("jol"), ...r("jon"), ...r("amo"), ...r("heb"),
  ...r("2ki", 15, 17), ...r("2ch", 26, 28), ...r("hos"), ...r("mic"), ...r("isa", 1, 39), ...r("2ti"), ...r("2pe"), ...r("jud"),
  ...r("2ki", 18, 20), ...r("2ch", 29, 32), ...r("isa", 40, 66), ...r("jhn"),
  ...r("2ki", 21, 23), ...r("2ch", 33, 35), ...r("nam"), ...r("zep"), ...r("hab"), ...r("jer", 1, 26), ...r("1jn"), ...r("2jn"), ...r("3jn"),
  ...r("jer", 27, 52), ...r("lam"), ...r("oba"), ...r("2ki", 24, 25), ...r("2ch", 36, 36),
  ...r("ezk", 1, 24), ...r("psa", 91, 106), ...r("ezk", 25, 48), ...r("dan"),
  ...r("ezr", 1, 6), ...r("hag"), ...r("zec"), ...r("psa", 107, 150), ...r("est"), ...r("ezr", 7, 10), ...r("neh"), ...r("mal"), ...r("rev"),
].flatMap(id => SPLITS[id] ? SPLITS[id].map(([s]) => s) : [id]);

// Holy week: Palm Sunday, Maundy Thursday, Good Friday, Easter.
const shift = (iso, n) => { const d = new Date(iso + "T00:00:00Z"); d.setUTCDate(d.getUTCDate() + n); return d.toISOString().slice(0, 10); };
const holyWeek = (easter, ids) => Object.fromEntries([-7, -3, -2, 0].map((n, i) => [shift(easter, n), [ids[i], ["棕枝主日", "濯足節", "受難日", "復活節"][i]]]));

// FESTIVALS: date -> [reading, name]. A festival reading is skipped in the main line.
export const FEASTS = {
  "2026-12-25": ["luk-2a", "聖誕節"],
  "2027-01-01": ["psa-90", "新年"],
  ...holyWeek("2027-03-28", ["mat-21", "mat-26", "mat-27", "mat-28"]),
  "2027-05-16": ["act-2", "五旬節"],
  "2027-11-25": ["psa-100", "感恩節"],
  "2027-12-24": ["mat-1", "平安夜"], "2027-12-25": ["mat-2", "聖誕節"],
  "2028-01-01": ["psa-65", "新年"],
  ...holyWeek("2028-04-16", ["luk-19", "luk-22", "luk-23", "luk-24"]),
  "2028-06-04": ["jol-2", "五旬節"],
  "2028-11-23": ["psa-136", "感恩節"],
  "2028-12-24": ["isa-9", "平安夜"], "2028-12-25": ["jhn-1", "聖誕節"],
  "2029-01-01": ["psa-121", "新年"],
  ...holyWeek("2029-04-01", ["jhn-12", "jhn-13", "jhn-19", "jhn-20"]),
  "2029-05-20": ["ezk-37", "五旬節"],
  "2029-11-22": ["psa-107", "感恩節"],
  "2029-12-24": ["mal-3", "平安夜"], "2029-12-25": ["rev-12", "聖誕節"],
  "2030-01-01": ["psa-145", "新年"],
};

export function makePlan() {
  const feastIds = new Set(Object.values(FEASTS).map(([id]) => id));
  const main = MAIN.filter(id => !feastIds.has(id));
  const plan = [];
  let day = START, i = 0;
  const lastFeast = Object.keys(FEASTS).sort().at(-1);
  while (i < main.length || day <= lastFeast) {
    if (FEASTS[day]) plan.push({ n: plan.length + 1, id: FEASTS[day][0], date: day, feast: FEASTS[day][1] });
    else if (i < main.length) plan.push({ n: plan.length + 1, id: main[i++], date: day });
    day = shift(day, 1);
  }
  return plan;
}

// All reading ids of the Bible, in canonical order (Luke 2 as two halves).
export const ALL_IDS = BOOKS.flatMap(b => r(b.key)).flatMap(id => SPLITS[id] ? SPLITS[id].map(([s]) => s) : [id]);

if (import.meta.url === `file://${process.argv[1]}`) {
  const plan = makePlan();
  const out = new URL("../data/plan.json", import.meta.url);
  writeFileSync(out, JSON.stringify(plan, null, 0).replace(/},{/g, "},\n{") + "\n");
  console.log(`plan: ${plan.length} nights, ${plan[0].date} to ${plan.at(-1).date}`);
}
