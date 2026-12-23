# 睡前讀經（bible-reading）

Mushding 的睡前讀經計畫：整本聖經，每晚一章，從 2026-12-21 開始，大約 3 年 3 個月讀完（1190 晚，路加福音 2 章分成兩晚）。

- 讀經頁：https://mushding.github.io/bible/ （GitHub Pages，由這個 repo 的 Hexo 部署；`source/bible/` 不經過 Hexo 渲染，見 `_config.yml` 的 `skip_render`）
- Android 桌面小工具：Claude artifact「睡前讀經」 https://claude.ai/artifact/Tr1iub6RdnaF6g3rgYXEzZ （slug `d9657ec3-12a8-475e-8c80-371ee5dfa91e`）
- 計畫說明文件（Claude Docs）：https://claude.ai/artifact/AmVN18goMGWkKE8uHqPrpi

做任何事之前先讀 `.claude/skills/bible-reading/SKILL.md`，裡面有完整流程。

## 現況（2026-12-23）

1190 晚的筆記和漫畫全部做完，每一章的漫畫都有人在讀經頁上看過圖。之後只剩修改：

- 改一章：`node scripts/flow.mjs redo <代碼> "要改什麼"`，開一個 agent 照 `chapter-brief.md` 重做，`flow.mjs reap` 結案，再照 `review-brief.md` 看圖，最後 build、verify、push。
- 失敗過的章記在 `regen.json`（`flow.mjs failures`），看過圖的章記在 `reviewed.json`。
- 不能用的圖在 `art/ban.json`；圖庫說明在 `art/parts/*.tsv`，改完跑 `node scripts/art.mjs merge`。

## 計畫的原則（使用者定的）

- 每晚 1 章，整本聖經每章只讀一次。
- 舊約照歷史年代走（約伯記放在創世記 11 章之後，詩篇按作者年代分段，先知書插進列王時期），中間穿插新約書卷，不要連續好幾個月只讀舊約或新約。
- 節期讀特別的經文：聖誕節（含平安夜）、新年、受難週（棕枝主日、濯足節、受難日、復活節）、五旬節、感恩節。節期讀過的章節，主線就跳過。
- 漏讀不用補兩章，隔天從停下來的地方接著讀；日期只是參考。

## 資料夾

| 路徑 | 內容 |
|---|---|
| `scripts/books.mjs` | 66 卷書：代碼、中文名、信望愛站縮寫、章數；id 解析（`psa-23`、`luk-2a`） |
| `scripts/plan.mjs` | **計畫順序的唯一來源**：`MAIN` 主線、`FEASTS` 節期 → `data/plan.json` |
| `scripts/text.mjs` | 下載 1919 年和合本（繁體、神版、公版；來源 open-bibles）→ `source/bible/text/<書>.json` |
| `scripts/build.mjs` | 產生 `source/bible/` 的 index.html、plan.json、day/<id>.json（一晚一檔）、q.json、art.html 圖庫頁 |
| `scripts/widget.mjs` | 把計畫順序寫進 `widget/widget.js` 的 PLAN 區塊 |
| `scripts/verify.mjs` | 推上去之前一定要跑，全部 ok 才能 commit |
| `notes/<id>.json` | 每一章的讀經筆記（前情提要、重點、默想、反思、禱告、參考資料） |
| `comics/<id>.json` | 每一章的 4–6 格漫畫：挑哪張圖、旁白、對話框、圖解（格式見 SKILL.md 2b） |
| `art/catalog.json` | 圖庫：3,300 多張 Wikimedia Commons 上的聖經插畫，每張有中文說明；`art/sources.json` 是作者和授權 |
| `scripts/flow.mjs` | 生產線：status／next／claim／brief／check，一章一個 agent（SKILL.md 2c） |
| `scripts/art.mjs`、`scripts/comic.mjs` | 找圖；檢查並輸出漫畫 |
| `refs/sources.json`、`scripts/refs.mjs` | 每一章自動附上的參考連結（影片、註釋、地圖） |
| `refs/videos.json` | 淡江教會「每日研經釋義」影片索引：影片 → 經文範圍（`scripts/videos.mjs` 產生） |
| `refs/transcripts/` | 影片逐字稿（不進 git，使用者在自己電腦用 yt-dlp 下載） |
| `page/index.html` | 讀經頁原始碼 |
| `widget/` | 小工具原始碼（widget.js、widget.json）；檢查工具產生的圖和 preview 不進 git |

## 常用指令（在 repo 根目錄）

```bash
node bible-reading/scripts/plan.mjs     # 改了 plan.mjs 之後
node bible-reading/scripts/widget.mjs   # 計畫順序變了之後
node bible-reading/scripts/build.mjs    # 每次改 notes 或 page 之後
node bible-reading/scripts/verify.mjs   # 每次 commit 之前
```

## 規則

- 漫畫只用圖庫裡有授權的圖（Sweet Publishing 是 CC BY-SA 3.0，其他是公版），頁面會標作者；不用火柴人、不放來路不明的圖。
- 對話框和引句只用和合本原文，不替聖經人物編話。

- 經文只用 1919 年和合本（神版，公版）原文，不改字；只有下載檔明顯打錯的字照 `data/text-fix.json` 更正。不要換成「新標點和合本」（有版權；看到泰爾、塞魯士、凱撒利亞就是那一版）。
- 筆記用繁體中文，用自己的話整理；引用講道或註釋時標明來源，不大段照抄。
- 筆記裡的節數範圍要正確（verify 會檢查）。
- `source/bible/` 是產出物，不要手改，改 `bible-reading/` 裡的原始檔再 build。
- 推到 main 就會自動部署（`.github/workflows/pages.yml`）。
