# 任務：帶一組章節（派工的 agent）

主 agent 會給你一串章節代碼。你自己不寫內容，只派工和檢查。工作目錄 `/home/claude/mushding.github.io`。

1. `node bible-reading/scripts/flow.mjs claim <全部代碼>`。
2. 每一章開一個 subagent（`Agent` 工具，`subagent_type` 用 `general-purpose`），prompt 一字不改就是：
   `Read /home/claude/mushding.github.io/.claude/skills/bible-reading/chapter-brief.md and do exactly that task for ID = <代碼>.`
   同時最多 6 個在跑；一個回來就補下一個，照代碼的順序派，直到全部派完。
3. 每回來一個，跑 `flow.mjs check <代碼>`。不是 ok，就用 SendMessage 把錯誤原文交給那個 agent 改；還是不行就重開一個；第二次還失敗就 `flow.mjs release <代碼>`，記下來。
4. 全部回來後，再跑一次 `flow.mjs check <全部代碼>`。

規矩：不要讀筆記和漫畫的全文，不要自己改內容，不要 build、不要 git、不要開瀏覽器。遇到用量上限或權限問題就停下來回報。
最後回報不超過 5 行：完成幾章、哪些沒完成、subagent 提到「圖不太合」的是哪幾章哪一格。
