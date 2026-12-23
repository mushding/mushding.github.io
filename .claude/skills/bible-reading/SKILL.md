---
name: bible-reading
description: Mushding 的睡前讀經計畫專案（bible-reading/）：寫或改每一章的讀經筆記、研究參考資料（信望愛站、淡江教會每日研經釋義逐字稿）、調整整本聖經的讀經順序和節期、重建並驗證 mushding.github.io/bible 讀經頁、更新 Android 桌面小工具。只要提到讀經計畫、讀經筆記、前情提要、默想問題、讀經頁或讀經小工具就用這個。
---

# 睡前讀經專案流程

專案在 repo 的 `bible-reading/`，先讀 `bible-reading/CLAUDE.md` 了解資料夾和原則。所有指令都在 repo 根目錄執行。

## 0. 每次開始

1. `git pull`，再跑 `node bible-reading/scripts/verify.mjs`，確定起點是乾淨的。
2. 看今天日期在 `bible-reading/data/plan.json` 的哪一晚，筆記要先做「接下來還沒有筆記的晚上」：
   `node -e 'const p=require("./bible-reading/data/plan.json"),fs=require("fs");const t=new Date().toISOString().slice(0,10);console.log(p.filter(x=>x.date>=t&&!fs.existsSync("bible-reading/notes/"+x.id+".json")).slice(0,14).map(x=>x.date+" "+x.id).join("\n"))'`
3. 一批做 7–14 晚，先做最近的。

## 1. 研究一章（每一章都要認真做，不可以跳過）

筆記一旦推上去就是靜態的，所以研究要一次做足。每一章依序：

1. **讀經文本身**：`source/bible/text/<書>.json` 的那一章，全部讀過，記下段落結構、人物、地點、關鍵字句和節數。
2. **前後文**：讀計畫裡「上一晚」是哪一章（不一定是同一卷書，見 plan.json），前情提要要從上一晚接起；如果上一晚是別卷書或節期，要說明現在回到哪裡、這卷書之前讀到哪裡。
3. **信望愛站**（WebFetch，不要用 curl）：
   - 經文與註釋：`brief` 會列出這一章所有參考連結；最有用的是「查經資料拾穗」（多本註釋摘錄）和「信望愛註釋」。用 WebFetch 讀 1–3 個
   - 書卷簡介、背景、研經資料：在站內找該卷的導論或「研經資料」頁
   - 記下有用的背景（作者、時代、地理、文化、原文字義、和其他經文的對照）。
4. **淡江教會每日研經釋義**（莊牧師）：見下面「逐字稿」。從 `refs/videos.json` 找出經文範圍和這一章有重疊的影片（通常 2–3 集），讀對應的逐字稿，整理牧師的重點、例子和應用。影片連結放進 notes 的 `refs`。
5. **自己想清楚**：這一章在整卷書和救恩歷史裡的位置；這一章讓人看見神是怎樣的一位；對今天的讀者（睡前、一個人讀）有什麼具體的回應。

## 2. 寫筆記 `bible-reading/notes/<id>.json`

```json
{
  "id": "mrk-1",
  "title": "4–8 字的章標題",
  "pre": "前情提要：80–150 字。從上一晚接起，交代背景（作者／時代／地點），說明這一章在整卷書的位置。",
  "key": ["1–13 節：……", "14–20 節：……", "21–45 節：……"],
  "q": "今晚默想：一個具體、可以用一兩句話回答的問題（也會顯示在小工具上，40 字內最好）",
  "r": ["反思 1：連到經文細節的問題", "反思 2：連到生活的問題"],
  "p": "一句禱告",
  "refs": [{ "label": "淡江教會研經釋義：可 1:1–13", "url": "https://www.youtube.com/watch?v=…" }]
}
```

寫作規則：
- 繁體中文，口語、溫和，像小組長在睡前陪讀；不要說教。
- `key` 2–4 段，用「a–b 節：」開頭，節數必須正確（verify 會檢查範圍）。
- 引用經文用和合本原字；引用講道或註釋要用自己的話整理，不大段照抄，並在 refs 附上來源。
- 節期那一晚（plan.json 有 `feast`），前情提要先說明今天是什麼節期、為什麼讀這段，明天回到哪裡。
- 不確定的史實或解經就不要寫。

## 2b. 畫漫畫 `bible-reading/comics/<id>.json`

每一章都有 4–6 格漫畫。圖不是自己畫的，是從圖庫（`art/catalog.json`，3,300 多張有授權的聖經插畫）挑的；頁面自動排版、標出處。

**先決定文體（kind），每種有自己的講法：**

| kind | 怎麼講 | 範例 |
|---|---|---|
| 故事 | 照情節走，每格一個動作；最後一格是轉折或結局，不要停在說教 | `mrk-2` |
| 律法 | 跟著一個人把流程走一遍；對照表、尺寸圖；最後一格可以指向新約怎樣成全（用 `ref`） | `lev-1` |
| 數字名單 | 不要念名單。用長條圖、方位圖、家譜箭頭，講出「為什麼要記這些」 | `num-2` |
| 詩歌 | 一格一個意象，詩句（quote）當主角；標題有背景故事的就用那個故事的圖 | `psa-42` |
| 智慧 | 兩種人的對比（duo）、一個小情境；約伯記要標明現在是誰在說話 | `psa-42`、`rom-4` |
| 先知 | 第一格先講時代：哪個王、哪個敵人（steps）；再來是先知看見什麼、神要說什麼、後來怎樣 | `hag-1` |
| 書信 | 誰在哪裡寫、教會出了什麼事；論證用 chain 或 duo；他引用的舊約故事用那一章的圖 | `rom-4` |
| 異象 | 照看見的次序畫；象徵用表列「看見的／經文自己的解釋」；經文沒解釋的就說沒有解釋 | `hag-1` |

```json
{ "id": "mrk-2", "kind": "故事",
  "panels": [
    { "img": "sw/luk-5-3", "v": "4", "cap": "他們不放棄，爬上屋頂，動手把房頂拆了！" },
    { "img": "sw/luk-5-4", "v": "4–5", "cap": "……", "say": { "who": "耶穌", "t": "小子，你的罪赦了。", "at": "r" } },
    { "img": "sw/gen-15-3", "v": "1–3", "cap": "……", "quote": "亞伯拉罕信神，這就算為他的義。" },
    { "img": "sw/jhn-1-4", "cap": "……", "quote": "看哪，神的羔羊", "ref": "jhn-1:29" },
    { "dia": { "type": "duo", "title": "…", "left": { "k": "…", "items": ["…"] }, "right": { "k": "…", "items": ["…"] } }, "v": "5–9", "cap": "……" } ],
  "gallery": [ { "img": "tn/271", "cap": "60 字以內，說這幅名畫畫了什麼、值得看哪裡" } ] }
```

- `cap` 8–64 字，口語，像講故事給朋友聽。看完六格的 cap，就知道這一章在講什麼。
- `say`（對話框，`at` 是說話的人在圖的左邊 l 或右邊 r，或 c＝沒有尖角、只寫名字，最常用）和 `quote`（詩句、經文當標題）的字**必須是和合本原文**，可以截短，最多 40 字；別處經文要加 `ref`。一章至少兩格有經文。絕不編人物的話。
- 圖解 `dia`：`table`（cols 2–4 欄、rows）、`steps`（items: k、t；時間線或流程）、`chain`（items 字串，箭頭相連）、`duo`（左右對照）、`bars`（items: [名稱, 數字]，unit）、`size`（items: name、l 長、h 高、w 寬，單位肘；旁邊自動畫一個 4 肘的人）、`camp`（center、inner、n、e、s、w：東南西北圍著中間）。一章最多 3 格，表格的字要短（手機寬度 350px）。
- 至少 2 格要有圖，能用圖就用圖。
- 挑圖：`node bible-reading/scripts/art.mjs chapter <id>` 看專屬圖；`art.mjs search 摩西 杖` 用中文說明找；同一段故事在平行經文（四福音、王上下對代上下）常常也有圖。說明要跟 cap 對得上：人物、動作、場景。拿不準就換一張，不要硬配。
- 借用別章的圖沒關係，頁面會自動標「借用 X 章的圖」。同一張圖最多借給 6 章（畫的就是這一章的圖不算，本章永遠可以用自己的圖），優先用「用過 0 次」的。
- 風格：一章以 `sw`（彩色漫畫）為主；沒有合適的才用 `to`、`tn`（Tissot 彩畫）、`do`、`sc`（黑白版畫）。`gallery` 放 0–2 張專門畫這一章的名畫，沒有就空的 `[]`。
- `pos`（像 `"50% 20%"`）是裁切的焦點；圖庫已經有預設，直式的圖想改才寫。

## 2c. 一章一個 agent（大量生產）

`scripts/flow.mjs` 管整條線：`status`（進度）、`next 8`（接下來哪幾章）、`claim`／`release`（避免兩個 agent 做同一章）、`brief <id>`（一次給齊經文、前一晚、專屬圖、參考連結）、`check <id>`（筆記和漫畫的所有規則）。

主 agent（subagent 自己不能再開 subagent，只能由主 agent 派工）：`wave 29` → 每章開一個 subagent → 等它們做完 → `reap` → `build`、`verify`、commit、push → 重複。

**失敗重做迴圈**：`reap` 檢查這一批每一章，沒過的寫進 `bible-reading/regen.json`（原因、時間、第幾次，進 git），下一次 `wave` 會把它們排在最前面，`brief` 會告訴新的 agent 上次為什麼沒過。agent 根本沒開起來、或看圖發現不合，用 `redo <id> "原因"` 手動退回。同一章失敗超過 3 次標成「卡住」，不再自動重試，由主 agent 親自處理。`failures` 看全部紀錄。主 agent 不要讀筆記全文，只看 check 的結果，抽查幾章就好。

給 subagent 的 prompt：`Read /…/.claude/skills/bible-reading/chapter-brief.md and do exactly that task for ID = <id>.`（規則都在 chapter-brief.md）

**看圖審稿**：做漫畫的 agent 看不到圖，所以推上線以後，每 20 章左右開一個審稿 agent（`toreview 20` 拿代碼，照 `review-brief.md` 做，要有 Claude in Chrome）。看過的記在 `reviewed.json`，不合的當場改或 `redo` 退回。

圖庫的說明來自 `art/parts/*.tsv`，用 `art.mjs merge` 併進 catalog。要看圖：`https://mushding.github.io/bible/art.html`（`#ids=sw/mrk-2-7,to/010` 看指定的幾張）。

## 3. 建置與驗證

```bash
node bible-reading/scripts/build.mjs
node bible-reading/scripts/verify.mjs   # 必須 ok
```

再在本機看一次頁面：`cd source/bible && python3 -m http.server 8765`，用瀏覽器（或 Playwright 截圖）打開 `http://127.0.0.1:8765/#<id>`，確認新筆記顯示正常、亮暗模式都能讀。

## 4. 推上去

```bash
git add bible-reading source/bible _config.yml .claude
git commit -m "bible-reading: notes for <起>–<迄>"
git push origin main
```

頁面讀的是 `source/bible/day/<id>.json`（一晚一個檔，build 產生）。GitHub Actions 的 Pages 部署約 1–2 分鐘（`gh run list -L 1` 看結果）。小工具會在下次載入時自動抓新的 `q.json`，**只加筆記不用重發小工具**。

## 5. 改讀經順序或節期

1. 只改 `scripts/plan.mjs` 的 `MAIN` 或 `FEASTS`（節期要放在主線還沒讀到、或已經從主線拿掉的章節）。
2. `node bible-reading/scripts/plan.mjs && node bible-reading/scripts/widget.mjs && node bible-reading/scripts/build.mjs && node bible-reading/scripts/verify.mjs`
3. 檢查已經寫好的筆記：前情提要裡「上一章」「明天」「新年」這類跟順序有關的字句要跟著改。
4. 計畫順序改了就要**重發小工具**（第 6 步），也要更新 Claude Docs 的計畫說明文件。
5. 已經讀過的晚上不要動（小工具用「讀了幾章」記進度，前面順序一變，進度會錯位）。

## 6. 更新 Android 小工具

小工具原始碼在 `bible-reading/widget/`，它是 Claude artifact `d9657ec3-12a8-475e-8c80-371ee5dfa91e`（Android widget 類型）。

1. 載入 `anthropic-skills:android-widget-builder` skill，照它「To change a widget」的流程：先讀 artifact 上的 live 檔案，和 `widget/` 比對，保留使用者在別的對話做的改動。
2. 對 `bible-reading/widget/` 跑那個 skill 的 `check.mjs`（需要 `replies.json`：`{"https://mushding.github.io/bible/q.json": <source/bible/q.json 的內容>}`），看圖、寫 review.json、`--page`，再用 `publish_files` 發佈 preview.json、widget.js、widget.json 到同一個 artifact。
3. 小工具的 state 只有 `reads`（每讀完一章記一筆日數）和 `q`；不要改這兩個 key 的意思，否則使用者的進度會不見。

## 7. 逐字稿（淡江教會每日研經釋義）

頻道每卷書有一個「<書名> 第二輪」播放清單（另有較舊的第一輪，例如「詩篇」「馬可福音」）。**只有 2024 年底以後的影片有字幕**（人工上的 zh-TW）；2023 年的馬可福音、2024 年初的路加福音、2022 年以前的影片都沒有字幕，自動字幕也沒有。雲端環境連不到 YouTube，要在使用者的 Mac 上跑。

1. 找播放清單：`yt-dlp --flat-playlist --print "%(id)s\t%(title)s" "<頻道>/playlists"`；某一章不在第二輪清單裡時，用 `<頻道>/search?query=詩篇90` 找舊的一輪。
2. 整理影片索引（不需要字幕，從標題解析經文範圍）：
   ```bash
   yt-dlp --flat-playlist --print "%(id)s\t%(title)s" "<播放清單網址>" > /tmp/pl.tsv
   node bible-reading/scripts/videos.mjs < /tmp/pl.tsv   # 合併進 refs/videos.json，解析不出的標題會列出來
   ```
   解析不出經文的標題列出來問使用者，不要猜。
3. 下載字幕（只抓 zh-TW / zh-Hant；不要用 `zh.*`，會連機器翻譯的字幕一起抓，YouTube 很快就回 429）：
   ```bash
   cd bible-reading/refs/transcripts
   yt-dlp --skip-download --write-subs --sub-langs "zh-TW,zh-Hant" --sub-format vtt --sleep-requests 1 \
     -o "%(upload_date)s %(id)s %(title)s.%(ext)s" "<播放清單網址>"
   ```
   下載完再跑一次 `videos.mjs`（不給 stdin 也可以），它會把字幕檔名填進 `transcript`。
4. 逐字稿有錯字和斷句問題；整理重點時以經文為準，牧師的說法用自己的話轉述。

頻道：https://www.youtube.com/@淡江教會-國度影音/playlists
