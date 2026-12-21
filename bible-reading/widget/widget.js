// 睡前讀經：整本聖經，每晚一章，從停下來的地方接著讀。
// 順序由 bible-reading/scripts/widget.mjs 從 data/plan.json 寫進下面的 PLAN 區塊，不要手改。
const M = Modifier;
const K = { ground: ColorProvider("#FFFFFF", "#1F1F1F"), ink: ColorProvider("#191919", "#EFEFEF"), soft: ColorProvider("#595959", "#B7B7B7"), box: ColorProvider("#EFEFEF", "#333333"), accent: ColorProvider("#191919", "#EFEFEF"), onAccent: ColorProvider("#FFFFFF", "#1F1F1F"), track: ColorProvider("#D8D8D8", "#424242") };

// PLAN:BEGIN
const NAMES = Object.fromEntries("gen:創世記 exo:出埃及記 lev:利未記 num:民數記 deu:申命記 jos:約書亞記 jdg:士師記 rut:路得記 1sa:撒母耳記上 2sa:撒母耳記下 1ki:列王紀上 2ki:列王紀下 1ch:歷代志上 2ch:歷代志下 ezr:以斯拉記 neh:尼希米記 est:以斯帖記 job:約伯記 psa:詩篇 pro:箴言 ecc:傳道書 sng:雅歌 isa:以賽亞書 jer:耶利米書 lam:耶利米哀歌 ezk:以西結書 dan:但以理書 hos:何西阿書 jol:約珥書 amo:阿摩司書 oba:俄巴底亞書 jon:約拿書 mic:彌迦書 nam:那鴻書 hab:哈巴谷書 zep:西番雅書 hag:哈該書 zec:撒迦利亞書 mal:瑪拉基書 mat:馬太福音 mrk:馬可福音 luk:路加福音 jhn:約翰福音 act:使徒行傳 rom:羅馬書 1co:哥林多前書 2co:哥林多後書 gal:加拉太書 eph:以弗所書 php:腓立比書 col:歌羅西書 1th:帖撒羅尼迦前書 2th:帖撒羅尼迦後書 1ti:提摩太前書 2ti:提摩太後書 tit:提多書 phm:腓利門書 heb:希伯來書 jas:雅各書 1pe:彼得前書 2pe:彼得後書 1jn:約翰一書 2jn:約翰二書 3jn:約翰三書 jud:猶大書 rev:啟示錄".split(" ").map(x => x.split(":")));
const SEQ = [
  "mrk:1-4 luk:2a@聖誕節 mrk:5-10 psa:90@新年 mrk:11-16 gen:1-11 jas:1-5 job:1-21 1th:1-5 job:22-42 gen:12-20 mat:21@棕枝主日",
  "gen:21-23 mat:26@濯足節 mat:27@受難日 gen:24 mat:28@復活節 gen:25-50 mat:3-20 mat:22-25 act:2@五旬節 exo:1-40 gal:1-6 lev:1-27",
  "2th:1-3 num:1-36 1co:1-16 deu:1-34 jos:1-24 2co:1-6 psa:100@感恩節 2co:7-13 jdg:1-21 mat:1@平安夜 mat:2@聖誕節 rut:1-4",
  "rom:1-2 psa:65@新年 rom:3-16 1sa:1-31 1ch:1-10 luk:1 luk:2b luk:3-18 luk:20-21 2sa:1-10 1ch:11-20 psa:1-3",
  "luk:19@棕枝主日 psa:4-6 luk:22@濯足節 luk:23@受難日 psa:7 luk:24@復活節 psa:8-41 act:1 act:3-15 jol:2@五旬節 act:16-28 2sa:11-24",
  "psa:42-64 psa:66-72 1ch:21-29 eph:1-6 1ki:1-11 2ch:1-9 col:1-4 phm:1 pro:1-31 php:1-4 sng:1-8 ecc:1-12",
  "psa:73-89 1ti:1-2 psa:136@感恩節 1ti:3-6 tit:1-3 1ki:12-22 2ch:10-20 1pe:1 isa:9@平安夜 jhn:1@聖誕節 1pe:2-5 2ki:1-2",
  "psa:121@新年 2ki:3-14 2ch:21-25 jol:1 jol:3 jon:1-4 amo:1-9 heb:1-13 2ki:15-17 2ch:26-28 hos:1-14 mic:1-7",
  "isa:1-8 isa:10-11 jhn:12@棕枝主日 isa:12-14 jhn:13@濯足節 jhn:19@受難日 isa:15 jhn:20@復活節 isa:16-39 2ti:1-4 2pe:1-3 jud:1",
  "2ki:18-20 2ch:29-32 isa:40-48 ezk:37@五旬節 isa:49-66 jhn:2-11 jhn:14-18 jhn:21 2ki:21-23 2ch:33-35 nam:1-3 zep:1-3",
  "hab:1-3 jer:1-26 1jn:1-5 2jn:1 3jn:1 jer:27-52 lam:1-5 oba:1 2ki:24-25 2ch:36 ezk:1-24 psa:91-99",
  "psa:101-106 ezk:25-36 ezk:38-48 dan:1-6 psa:107@感恩節 dan:7-12 ezr:1-6 hag:1-2 zec:1-14 psa:108-110 mal:3@平安夜 rev:12@聖誕節",
  "psa:111-116 psa:145@新年 psa:117-120 psa:122-135 psa:137-144 psa:146-150 est:1-10 ezr:7-10 neh:1-13 mal:1-2 mal:4 rev:1-11",
  "rev:13-22",
].join(" ");
// PLAN:END

const SITE = "https://mushding.github.io/bible/";
const ASK = "今天這章讓我看見神是怎樣的一位？我要怎麼回應？";
const HALVES = { "luk-2a": ":1–20", "luk-2b": ":21–52" };
// "mrk:1-4" -> mrk-1 … mrk-4 ; "luk:2a@聖誕節" -> luk-2a, feast 聖誕節
const PLAN = SEQ.split(" ").flatMap(run => {
  const [, key, from, half, to, feast] = /^(\w+):(\d+)([ab]?)(?:-(\d+))?(?:@(.+))?$/.exec(run);
  return Array.from({ length: (to ? +to : +from) - +from + 1 }, (_, i) => {
    const ch = +from + i, id = key + "-" + ch + half;
    return { id, ref: NAMES[key] + " " + ch + (HALVES[id] ?? ""), feast: feast ?? null };
  });
});
const linkOf = p => SITE + "#" + p.id;
const WINDOW = 30;   // questions kept for the next nights

// DATES
const DAY = 86400000;
const dayAt = (year, month, day) => Date.UTC(year, month - 1, day) / DAY;
const FORMATS = new Map(), formatOf = (locale, options) => { const key = locale + JSON.stringify(options); if (!FORMATS.has(key)) FORMATS.set(key, new Intl.DateTimeFormat(locale, options)); return FORMATS.get(key); };
const dayOf = (when, zone) => {
  const date = new Date(when), p = {};
  for (const { type, value } of formatOf("en-US", { timeZone: zone, year: "numeric", month: "numeric", day: "numeric" }).formatToParts(date)) p[type] = +value;
  return dayAt(p.year, p.month, p.day);
};
const partsOf = day => { const d = new Date(day * DAY); return { month: d.getUTCMonth() + 1, n: d.getUTCDate() }; };
const midnights = (now, n = 3) => Array.from({ length: n }, (_, i) => { const d = new Date(now); return { at: new Date(d.getFullYear(), d.getMonth(), d.getDate() + i + 1).getTime() + 1000, state: {} }; });
const streak = (markOf, today) => { let n = 0; for (let day = markOf(today) ? today : today - 1; markOf(day) && n < 3660; day--) n++; return n; };
const START = dayAt(2026, 12, 21);
const sayDate = day => { const p = partsOf(day); return p.month + "/" + p.n; };

// SYSTEM
const edge = ctx => (ctx.width < 150 || ctx.height < 130 ? 16 : 20);
const say = (text, size, weight, color, m = M, more) => Text(String(text), m, { fontSize: size, fontWeight: weight, color, letterSpacing: 0, maxLines: 1, overflow: TextOverflow.Ellipsis, ...(more?.maxLines > 1 && size < 20 ? { lineHeight: size * 1.3 } : {}), ...more });
const well = (m, ...kids) => Column(m.background(K.box, RoundedCornerShape(16)).padding({ horizontal: 14, vertical: 12 }), ...kids);
const linesOf = (text, w, size, ctx) => Math.ceil([...text].length / Math.max(1, Math.floor(w / (size * 1.02 * ctx.fontScale))));

async function loadQuestions(ctx) {
  const res = await fetch(SITE + "q.json");
  if (!res.ok) throw new Error("q.json " + res.status);
  const all = await res.json();
  if (!all || typeof all !== "object") throw new Error("q.json shape");
  const pos = ctx.state.reads.length, q = {};
  for (const p of PLAN.slice(Math.max(0, pos - 1), pos + WINDOW)) if (typeof all[p.id] === "string") q[p.id] = all[p.id].slice(0, 200);
  ctx.state.q = q;
}

widget = {
  initialState: { reads: [], q: {} },   // reads: 每讀完一章記一筆（那天的日數）；q: 接下來幾晚的默想問題
  refreshMinutes: 720,
  async load(ctx) { await loadQuestions(ctx); },
  timeline(ctx) { return midnights(ctx.now); },
  actions: {
    read(ctx) {
      const today = dayOf(ctx.now, ctx.timeZone), reads = ctx.state.reads;
      if (reads.length >= PLAN.length) { ctx.state.reads = []; return; }
      // One chapter a night: once tonight is read, the day is over until midnight, unless there is catching up to do.
      if (reads.includes(today) && reads.length >= today - START + 1) return;
      ctx.state.reads = [...reads, today];
    },
    undo(ctx) { ctx.state.reads = ctx.state.reads.slice(0, -1); },
  },
  render(ctx) {
    const W = ctx.width, H = ctx.height, f = ctx.size, E = edge(ctx), reads = ctx.state.reads, pos = reads.length, over = pos >= PLAN.length;
    const today = dayOf(ctx.now, ctx.timeZone), doneToday = reads.includes(today), run = streak(d => reads.includes(d), today);
    const item = over ? null : PLAN[pos];
    // Where the plan says tonight is: `due` chapters should be read before tonight's.
    const due = Math.min(PLAN.length, Math.max(0, today - START)), diff = pos - due;
    const behind = today >= START && diff < 0 ? -diff : 0, ahead = today >= START && diff > 1 ? diff - 1 : 0;
    // Tonight is read: the day is over until midnight. The widget shows what was read, not the next chapter.
    // Catching up: more than one a night is fine until tonight's chapter is read.
    const rest = doneToday && !over && pos >= due + 1, justRead = rest ? PLAN[pos - 1] : null, canRead = !rest;
    const WEEK = "日一二三四五六", dateWord = sayDate(today) + "（" + WEEK[new Date(today * DAY).getUTCDay()] + "）";
    const shown = rest ? justRead : item;
    const q = shown ? (ctx.state.q?.[shown.id] ?? ASK) : "";
    const state = over ? "計畫完成" : today < START ? (START === today + 1 ? "明晚開始" : sayDate(START) + " 開始") : behind ? "落後 " + behind + " 天" : ahead ? "超前 " + ahead + " 天" : rest ? "今日已結束" : item.feast ? item.feast : "今晚讀經";
    const flat = f === "wide" && H < 160, big = f === "large", BAR = f === "small" || f === "wide" ? 20 : 16;
    const col = (f === "wide" ? (W - 2 * E - 16) / 2 : W - 2 * E) - BAR - 12, lbl = col < 120 || flat ? 13 : 15;
    // Today's date leads the label where it fits, so the widget always says which day it is.
    const head = col >= 210 && today >= START && !over ? dateWord + " · " + state : col >= 160 && today >= START && !over ? sayDate(today) + " · " + state : state;
    // The level: a tall track at the end that fills from the foot as the plan is read.
    const level = m => Box(m.width(BAR).clip(CircleShape).background(K.track).semantics({ contentDescription: "已讀 " + pos + " 章，共 " + PLAN.length }), { contentAlignment: Alignment.BottomCenter },
      Box(M.fillMaxWidth().fillMaxHeight(0.1 + 0.9 * pos / PLAN.length).background(K.accent)));
    const undo = IconButton(M.size(20).requiredSize(32).alpha(pos > 0 ? 1 : 0), { onClick: pos > 0 ? action("undo") : null, enabled: pos > 0 }, Icon("arrowBendUpLeft", M.size(20), { tint: K.soft, contentDescription: "復原上一章" }));
    const topRow = Row(M.fillMaxWidth(), { verticalAlignment: Alignment.CenterVertically, horizontalArrangement: Arrangement.spacedBy(6) },
      col >= 130 ? Icon(behind ? "warning" : rest || ahead || over ? "checkCircleFilled" : "book", M.size(20), { tint: K.ink }) : null, say(head, lbl, behind ? FontWeight.Bold : FontWeight.Normal, behind ? K.ink : K.soft, M.weight(1)), undo);
    const text = over ? (col < 150 ? "全部\n讀完了" : "全部讀完了") : rest ? (col < 150 ? "好棒！\n讀完了" : "好棒！讀完了") : col < 150 ? item.ref.replace(" ", "\n") : item.ref, top = flat ? 20 : col >= 200 ? 34 : 28;
    const heroText = (m, most) => Text(text, m, { fontSize: most, fontWeight: FontWeight.Bold, color: K.ink, letterSpacing: 0, maxLines: 2, autoSize: TextAutoSize.StepBased({ minFontSize: 13, maxFontSize: most }) });
    const heroNode = (m = M) => Box(m.fillMaxWidth().heightIn({ min: 40 }).then(shown ? M.clickable(openUrl(linkOf(shown))) : M), { contentAlignment: Alignment.CenterStart }, heroText(M, top));
    // Behind: name the chapter that the plan has for tonight, so today is never lost. Resting: what was read tonight.
    const [metaHead, metaRef] = behind && PLAN[due] ? [col >= 200 ? "今天的進度：" : "今天：", PLAN[due].ref] : rest && justRead ? [col >= 200 ? "今晚讀了 " : "今晚：", justRead.ref] : [null, null];
    const metaText = metaRef ? metaHead + metaRef : (run > 0 && col >= 150 ? "連續 " + run + " 晚 · " : "") + (col >= 90 ? "已讀 " : "") + pos + "/" + PLAN.length;
    const meta = metaRef && col < 150
      ? Column(say(metaHead.replace("：", ""), 13, FontWeight.Normal, K.soft), say(metaRef.replace(" ", "\n"), 13, FontWeight.SemiBold, K.ink, M, { maxLines: 2 }))
      : say(metaText, 13, behind ? FontWeight.SemiBold : FontWeight.Normal, behind ? K.ink : K.soft, M, { maxLines: 2 });
    const word = over ? "從頭再讀" : !canRead ? "明天見" : "讀完了";
    const button = m => Button(m.height(big ? 44 : 40), { onClick: action("read"), enabled: canRead, shape: CircleShape, colors: ButtonDefaults.buttonColors({ containerColor: K.accent, contentColor: K.onAccent }), contentPadding: PaddingValues({ horizontal: 8 }) },
      col >= 110 ? [Icon(over ? "arrowCounterClockwise" : !canRead ? "checkCircleFilled" : "check", M.size(20), { bold: true }), Spacer(M.width(6))] : null, say(word, 15, FontWeight.SemiBold));
    const qLines = (w, s) => shown ? linesOf(q, (w - 28) * 0.9, s, ctx) : 99;
    const question = (m, s, lines) => well(m, say(q, s, FontWeight.Normal, K.ink, M, { maxLines: lines + 1 }));
    const page = M.fillMaxSize().padding(E);
    const root = body => MaterialTheme({ colorScheme: { primary: K.accent, onPrimary: K.onAccent } }, Surface({ color: K.ground, contentColor: K.ink }, body));
    const withLevel = (m, ...kids) => Row(m, { horizontalArrangement: Arrangement.spacedBy(12) }, Column(M.weight(1).fillMaxHeight(), ...kids), level(M.fillMaxHeight()));

    if (flat) return root(Row(M.fillMaxSize().padding({ horizontal: E, vertical: 12 }), { verticalAlignment: Alignment.CenterVertically, horizontalArrangement: Arrangement.spacedBy(10) },
      Column(M.weight(1), say(head, 13, behind ? FontWeight.Bold : FontWeight.Normal, behind ? K.ink : K.soft),Box(M.fillMaxWidth().heightIn({ min: 32 }).then(item ? M.clickable(openUrl(linkOf(item))) : M), { contentAlignment: Alignment.CenterStart }, heroText(M, 20))),
      undo, FilledIconButton(M.size(40), { onClick: action("read"), enabled: canRead, colors: IconButtonDefaults.filledIconButtonColors({ containerColor: K.accent, contentColor: K.onAccent }) }, Icon(over ? "arrowCounterClockwise" : !canRead ? "checkCircleFilled" : "check", M.size(20), { bold: true, contentDescription: word })),
      level(M.fillMaxHeight())));
    if (f === "wide") {
      const qs = qLines(col + BAR + 12, 13), showQ = !over && qs <= 4 && H >= 180;
      return root(Row(page, { horizontalArrangement: Arrangement.spacedBy(16) },
        Column(M.weight(1).fillMaxHeight(), topRow, withLevel(M.weight(1).fillMaxWidth(), heroNode(M.weight(1)), H >= 180 ? meta : null, Spacer(M.height(8)), button(M.fillMaxWidth()))),
        showQ ? question(M.weight(1).fillMaxHeight(), 13, qs) : Column(M.weight(1).fillMaxHeight(), { verticalArrangement: Arrangement.Center }, say(over ? "整本聖經讀完了" : rest ? "明天" : "下一章", 13, FontWeight.Normal, K.soft), say(over ? "" : PLAN[rest ? pos : pos + 1]?.ref ?? "沒有了", 15, FontWeight.SemiBold, K.ink, M, { maxLines: 2 }))));
    }
    if (f === "small") return root(Column(page, topRow, withLevel(M.weight(1).fillMaxWidth(), heroNode(M.weight(1)), H >= 180 ? meta : null, Spacer(M.height(8)), button(M.fillMaxWidth()))));
    // tall and large
    const roomQ = H - 2 * E - (32 + 48 + 34 + (big ? 44 : 40) + 24);
    const qs = qLines(col, 15), qH = (qs + 0.5) * 19.5 * ctx.fontScale + 24, showQ = !over && qH <= roomQ;
    const after = rest ? pos : pos + 1;   // the first chapter still to come
    const coming = PLAN.slice(after, after + 12).map((p, k) => ({ p, k }));
    const nextLine = !showQ && !over && !behind && PLAN[after] ? Column(M.fillMaxWidth(), say(rest ? "明天" : "下一章", 13, FontWeight.Normal, K.soft), say(PLAN[after].ref, 15, FontWeight.SemiBold, K.ink, M, { maxLines: 2 })) : null;
    // Four weeks of nights, a dot a night (filled when read), tonight ringed.
    const dotsH = big ? 2 * (col / 14) + 12 : 0;
    const afterQ = roomQ - (showQ ? qH + 12 : 0), showDots = big && afterQ >= dotsH, gridH = afterQ - (showDots ? dotsH : 0), grid = big && coming.length >= 2 && gridH >= 30;
    const from = Math.max(START, today - 27), days = Array.from({ length: 28 }, (_, i) => from + i);
    const weeks = Dots(M.fillMaxWidth().semantics({ contentDescription: "這四週讀了 " + days.filter(d => reads.includes(d)).length + " 晚" }), { data: days.map(d => (reads.includes(d) ? 1 : d < today ? 0.3 : 0)), columns: 14, gap: 0.3, shape: "circle", color: K.accent, today: today - from });
    const cell = r => Row(M.fillMaxWidth().heightIn({ min: 40 }).clickable(openUrl(linkOf(r.p))), { verticalAlignment: Alignment.CenterVertically, horizontalArrangement: Arrangement.spacedBy(6) },
      say(r.p.ref, 15, FontWeight.SemiBold, K.ink, M.weight(1), { autoSize: TextAutoSize.StepBased({ minFontSize: 12, maxFontSize: 15 }) }), say(sayDate(START + after + r.k), 13, FontWeight.Normal, K.soft));
    return root(Column(page, topRow, withLevel(M.weight(1).fillMaxWidth(), heroNode(), meta, Spacer(M.height(12)),
      showQ ? question(M.fillMaxWidth(), 15, qs) : big ? null : nextLine,
      showDots ? Spacer(M.height(12)) : null, showDots ? weeks : null,
      grid ? Spacer(M.height(4)) : null,
      grid ? LazyVerticalGrid(M.weight(1), { columns: GridCells.Fixed(col >= 290 ? 2 : 1), horizontalArrangement: Arrangement.spacedBy(16) }, items(coming, { key: r => r.p.id }, cell)) : Spacer(M.weight(1)),
      Spacer(M.height(12)), button(M.fillMaxWidth()))));
  },
};
