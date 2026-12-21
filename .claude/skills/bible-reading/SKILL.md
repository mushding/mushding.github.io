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
   - 經文與註釋：`https://bible.fhl.net/new/read.php?chineses=<縮寫>&chap=<章>`（縮寫見 books.mjs 的 abbr）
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

GitHub Actions 的 Pages 部署約 1–2 分鐘（`gh run list -L 1` 看結果）。小工具會在下次載入時自動抓新的 `q.json`，**只加筆記不用重發小工具**。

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
