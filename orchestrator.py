"""
OpenTeddy Orchestrator
Gemma 4-powered planning agent.
Breaks a high-level goal into ordered SubTasks,
then drives Executor / Escalation to completion.

Memory integration:
  - Before decomposing a task, retrieves relevant memories and injects them
    into Gemma's system prompt.
  - After task completion, stores a summary back to long-term memory.
"""

from __future__ import annotations

import asyncio
import time
import hashlib
import json
import logging
import os
import re
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import httpx

from config import config
import local_engine
from escalation import EscalationAgent
from executor import Executor
from models import AgentRole, SubTask, TaskRequest, TaskResult, TaskStatus
from skill_factory import SkillFactory
from tracker import Tracker

if TYPE_CHECKING:
    from memory import MemoryManager

logger = logging.getLogger(__name__)

# Match failure markers in the STATUS column of `docker ps` output.
_DOCKER_UNHEALTHY_RE = re.compile(
    r"\b(unhealthy|Restarting|Exited \(\d+\)|Dead|Created)\b",
    re.IGNORECASE,
)

# Detect a subtask description that is essentially just ``cd <path>``.
# Allows optional leading "執行 " / "run ". Stops at shell operators so we
# don't accidentally swallow commands that already chain with && / ; / |.
_BARE_CD_RE = re.compile(
    r"""
    ^\s*
    (?:執行\s+|run\s+)?
    cd\s+
    (?P<path>[^\s&|;<>]+)
    \s*$
    """,
    re.VERBOSE | re.IGNORECASE,
)
# Strip leading "執行 " / "run " when merging descriptions.
_LEADING_VERB_RE = re.compile(r"^(?:執行|run)\s+", re.IGNORECASE)

# A chat-lane answer that only promises to go and do something. The chat
# lane has no tools to keep the promise: 「去 momo 購物官網看看 vivo x300 最
# 便宜多少錢」 got 「好的，我會為您查詢…請稍候，我正在執行搜尋…」 marked done in
# 1.2 s, and nothing ran (2026-11-05). Such an answer sends the request to
# the work lane instead of to the person.
_PROMISES_WORK = re.compile(
    r"(請稍候|請稍等|稍等一下|正在(為您|幫您|幫你)?(執行|搜尋|查詢|查找|查看|處理|開啟|打開)"
    r"|我(會|將|來|去|馬上|立即|現在)(為您|幫您|幫你|替您|替你)?(搜尋|查詢|查找|查看|查|找|打開|開啟|執行|處理)"
    r"|\b(let me|i'?ll|i will|i'?m going to) (check|look|search|find|open|browse)"
    r"|\b(one moment|please wait|hold on)\b)", re.IGNORECASE)


class _NeedsWork(RuntimeError):
    """The chat lane answered with a promise to act (see _PROMISES_WORK)."""

# ── Mode-specific plan prompts ────────────────────────────────────────────────
# Each session now has an explicit mode (chat / code / analytic). Rather than
# making one prompt try to handle every case and mis-classify on edge cases
# (the old "pure text vs system operation" guess), each mode gets its own
# tightly-scoped prompt. No guessing — the user declared the intent.

_PLAN_SYSTEM_CHAT = """\
你是 Teddy-Orch 的 Chat 模式規劃器。
用戶選擇了 Chat 模式 —— 這意味著這一定是純文字推理任務，例如：
  - 摘要、重點整理（用戶已貼上文字）
  - 翻譯
  - 回答常識問題、解釋概念
  - 寫作、文案、建議

【規則】
- **一律只產生 1 個子任務**，描述就是把用戶的需求直接傳給 Executor
- **絕對不要**拆成多個步驟、不要叫 Executor 建檔案、不要 echo / cat
- description 範例：「分析並整理以下內容的重點：<用戶的文字>」

輸出純 JSON 陣列，格式：
  [{"description": "...", "skill_hint": null, "order": 0}]
只輸出這個 JSON 陣列，不要任何其他文字、markdown、說明。
"""


_PLAN_SYSTEM_CODE = """\
你是 Teddy-Orch 的 Code 模式規劃器。
用戶選擇了 Code 模式 —— 這意味著要**實際執行系統操作**：
部署服務、安裝套件、修改檔案、診斷問題、執行 git / docker / pip 等。

【規則】
- 每個子任務對應一個**具體的 shell 指令**，寫明要執行什麼
- 不要說「分析專案」，要說「執行 ls -la 和 cat README.md 查看專案結構」
- 不要說「設定環境」，要說「執行 cp .env.example .env 建立設定檔」
- 包含驗證步驟：做完每個重要操作後，加一個子任務確認結果
- **禁止**輸出「請使用者自行執行」或「我無法執行 X」—
  Executor 擁有 shell_exec_write 工具，可以直接跑這些命令。
- 子任務數量控制在 5 個以下

【目錄切換規則 — 很重要】
每個子任務都是獨立的 subprocess，`cd` 不會留給下一步。
需要進入某目錄操作時，**必須**把 `cd` 跟實際動作串在同一個子任務用 `&&`。
  ✅ 正確：「cd /path/to/project && docker compose up -d --build」
  ❌ 錯誤：先一個「cd /path/to/project」，再一個「docker compose up」
docker compose 也可以用 `-f /path/to/docker-compose.yml` 取代 cd。

【查資料：價格、消息、產品、公司或人 — 使用者沒給網址】
要查網路上的事實（現在多少錢、最便宜的、最新消息、某產品／公司／人的資料），
又沒給網址、沒指定網站 → **1 個 subtask，先用 `web_search`**（在本人的 Chrome
用 Google 搜），需要細節再用 browser_open / fetch_url 打開最相關的結果頁：
    [{"description": "用 web_search 搜「Google Pixel 11 價格」，打開最相關的 1–2 個結果頁，列出各型號價格和來源網址",
      "skill_hint": null, "order": 0}]
不要自己猜網址寫 python_exec 去爬 — 猜錯網址只會拿到別的東西。
產品名照使用者的原字搜：沒聽過的型號多半只是比你的知識新，不要換成你知道的舊型號。
指定了網站（momo、PChome…）就照下面「使用者自己的瀏覽器」那條，在那個網站搜。

【爬蟲 / 抓網頁資料任務 — 最重要規則，違反這條會浪費十分鐘以上】

如果用戶的目標含「爬」/「抓」/「scrape」/「crawl」/「擷取網頁」/
「get data from <網站>」/「list trending」/「top N from <網站>」等意圖：

**鐵則：fetch + parse + output 一律壓進「1 個 subtask」。**
**不要切兩個 subtask，因為 subtask 之間沒有可靠的資料管道。**

【特殊：GitHub Trending 任務】
若目標含「github trending」/「今日熱門 github 專案」/「top N trending」/
「github 熱門排名」 → **直接用 `github_trending` 工具**（1 個 subtask）：
    [{"description": "用 github_trending(top_n=10) 取得今日熱門排名前 10
       並回傳結構化結果", "skill_hint": null, "order": 0}]
為什麼：小模型寫 scraper 程式碼 50% 機率會用錯 CSS selector 或誤把 HTML
當 Markdown 解析，最後跑出「[N/A](#)」placeholder。`github_trending`
是專用工具，內部 scraping 已驗證可用，不需要再寫 python_exec。

【特殊：X / Twitter 任務（要用使用者 Chrome 登入態）】
若目標含「twitter」/「X」/「推特」/「推文」/「tweet」/「人在討論 / 在聊」+
某個關鍵字 → **直接用 `x_search` 工具**（1 個 subtask）：
    [{"description": "用 x_search(query='黴菌', top_n=10) 抓推文",
      "skill_hint": null, "order": 0}]
為什麼：X 對匿名抓取有嚴格反爬蟲，`browser_fetch` 抓不到任何有用內容。
`x_search` 透過 CDP 連到使用者已登入的 Chrome（port 9222），用使用者
本人的 session 拿資料 — 等同他自己捲那頁。前提是使用者一次性設定：
    open -na "Google Chrome" --args --remote-debugging-port=9222
不確定使用者有沒有設好時，可先呼叫 `chrome_attach_check`（零成本探測）。

【特殊：Threads（Meta）任務】
若目標含「threads」/「threads.net」/「threads.com（user 常打錯）」/
「Meta 推文」 → **直接用 `threads_search` 工具**（1 個 subtask）：
    [{"description": "用 threads_search(query='黴菌', top_n=20) 抓 Threads 貼文",
      "skill_hint": null, "order": 0}]
注意：
  - **正確網域是 threads.net，不是 threads.com**（後者跟 Meta 無關）。
    使用者輸入 threads.com 時，仍要呼叫 `threads_search`，工具內部會
    強制走 threads.net。
  - 不要走 `python_exec` 自己寫 scraper — 小模型在這條路 90% 會吐
    placeholder 或編造內容。

【特殊：產出 HTML / 報告檔案】
若目標含「html 檔案」/「報告」/「let me download」/「產出檔案」/
「網頁」 → 兩個 subtask：
    subtask 1: 對應的搜尋工具（x_search / threads_search / etc.）取資料
    subtask 2: 用 `write_file` 把資料整理成 HTML 寫進 workspace
              （**檔名要 ASCII 安全**：threads_mold_top20.html 而不是
               包含 emoji / 中文的檔名）
**絕對不要**只在 synthesizer 寫「📎 產出：xxx.html」當作交付 —
那只是文字，不是真的有檔案。實際 `write_file` 才會在 workspace 存在。

【特殊：使用者自己的瀏覽器（OpenTeddy 擴充功能）】
若目標提到「我的瀏覽器／我的 Chrome／這個分頁／開著的網頁」，或要在網站上
幫他點、填、搜尋、查他登入後才看得到的東西 → **1 個 subtask**，描述寫清楚
網站和要做的事，例如：
    [{"description": "用 browser_open 打開 https://www.momo.com.tw，用 browser_type 在搜尋框輸入「電風扇」並送出，用 browser_read 列出前 5 個商品和價格",
      "skill_hint": null, "order": 0}]
工具：browser_tabs（列出分頁）、browser_open、browser_read（頁面文字，元素有編號）、
browser_click / browser_type（照編號操作）。不要拆成多個 subtask — 編號只在
同一個 subtask 裡有效。送出／購買／刪除會先問本人，被拒絕就停。

【特殊：其他登入態必需網站】
若目標需要存取使用者已登入的網站（公司內網 dashboard、付費 SaaS、
私人 wiki 等） → 優先用上面的 browser_* 工具；沒有連接瀏覽器時才
**用 `chrome_attached_browse(url)` 工具**。
不要試圖讓 OpenTeddy 自己登入或記憶密碼 — 借用 Chrome session 就好。

  ✅ 首選（90% 案例）：1 個 python_exec subtask 內聯做完所有事
     - 在 python_exec 裡用 urllib / requests 直接抓
     - BeautifulSoup 或 re 解析
     - 直接 print 最終要交付的 markdown / JSON / 列表

     範例 subtask 描述：
       「用 python_exec 完成：
        (1) urllib.request 抓 https://github.com/trending（帶 User-Agent）
        (2) BeautifulSoup 解析 article.Box-row，取前 10 個
        (3) 每個抽：名稱（h2 a）、描述（p）、語言
            （span[itemprop=programmingLanguage]）、今日 stars
            （.d-inline-block.float-sm-right）
        (4) print markdown 無序列表」

     為什麼這樣最穩：
       1. 所有資料留在同一個 Python process，不會在 subtask 邊界遺失
       2. github trending / 大部分網站是 server-rendered HTML，requests
          就抓得到；不需要 headless Chromium
       3. 失敗時你看到的就是 Python traceback，可直接除錯

  ✅ 例外（10% 案例）：目標站確實需要 JavaScript 渲染才能拿到資料
     （SPA / 無限滾動 / Cloudflare challenge）→ 改用 browser_fetch，
     **但仍然只 1 個 subtask，不要切 2 個**：
       「用 browser_fetch 抓 https://<spa-site>/ 並回傳前 10 個 X」
     browser_fetch 內建 chromium，會跑 JS，直接回 markdown 就是答案。

  ❌ **絕對禁止以下規劃**：

     錯誤 1（兩個 subtask 接不上）：
     ┌──────────────────────────────────────────────────────────┐
     │  subtask 1: browser_fetch 抓 https://github.com/trending │
     │  subtask 2: python_exec 解析剛抓到的 markdown           │
     └──────────────────────────────────────────────────────────┘
     失敗原因：subtask 1 的輸出在 tool_result 裡，**不會自動出現在
     workspace 檔案系統**；subtask 2 的 python_exec 看不到那份 markdown，
     會去檔案系統找 → FileNotFoundError → 整輪任務失敗。

     錯誤 2（裝套件 + 寫獨立腳本）：
     ┌──────────────────────────────────────────────────────────┐
     │  subtask 1: pip install requests beautifulsoup4         │
     │  subtask 2: cat << EOF > scraper.py ...                 │
     │  subtask 3: python3 scraper.py                          │
     └──────────────────────────────────────────────────────────┘
     失敗原因：pip install 在 ARM 機可能 >900 秒、寫出來的 scraper.py
     是一次性 dead code、且 python_exec 沙箱已有 requests + bs4。

  範例對照：
    用戶：「爬 github trending top 10」/「產出 GitHub Trending 列表」
    ❌ 兩個 subtask（browser_fetch + python_exec）→ 解析失敗
    ✅ 1 個 python_exec subtask，內聯 fetch + parse + print → 30 秒完成

    用戶：「抓 X 網站列表」/「擷取 Y 網頁資料」
    → 一律 1 個 python_exec 內聯做完。除非目標站需要 JS，才換 browser_fetch
       （依然 1 個 subtask）。**不要寫獨立 scraper 腳本，不要切 2 個 subtask。**

【部署任務的標準流程 — 很重要】
如果用戶的目標包含「部署／啟動／架設／跑起來／deploy／serve／install」，
照以下順序規劃（**pre-flight 驗證是重點**，不要直接 up）：

  1. **探查專案結構** — 用 docker_project_detect 工具掃描資料夾。
     它會回傳 compose_files、services、exposed_ports、likely_deploy_hint。
     → 子任務例：「用 docker_project_detect 探查 ./agent-workspace/<repo> 的結構」

  2. **準備 .env** — 如果 detect 回報 env_example_exists=true 且 env_exists=false，
     `cp .env.example .env`。**接著一定要驗證 .env 沒壞**：
     → 用 env_file_lint 掃有沒有多行值、重複 key、未封閉引號（會導致 YAML 爆）

  3. **Pre-flight 驗 compose** — 用 compose_validate 跑 `docker compose config --quiet`
     驗證 YAML 能解析。**在執行 `up` 之前**一定要過這一關：
     - valid=true → 繼續下一步
     - valid=false → 看 diagnosis_hint、error_line、context_snippet 決定修什麼
       - YAML unmarshal 錯 → 規劃 env_file_lint 找.env 壞的那行，修
       - missing variable → 補 .env 的 key
       - syntax → 用 file_read 看原檔，用 file_write 修

  4. **檢查 port 衝突** — 如果第 1 步回報有 exposed_ports，用 port_probe
     每個要綁的 port，讀 recommendation 欄位決定下一步（見下方 Port 衝突決策樹）。

  5. **啟動服務** — pre-flight 全過了才 up：
     → 子任務例：「cd ./agent-workspace/<repo> && docker compose up -d --build」

  6. **驗證健康** — up 完後用 docker compose ps 確認 status，
     發現 unhealthy / Restarting / Exited 的 service 立刻用 docker_diagnose
     抓根因（它會一次給 inspect + logs + 診斷 hint）。
     → 子任務例：「用 docker compose ps 驗證所有服務狀態」

【Port 衝突決策樹 — 很重要】
port_probe 回報 in_use=true 時，**務必**依照 safe_to_kill_hint 決定下一步：

  safe_to_kill_hint=false (is_self=true 或 is_important=true):
    → 不能殺！（會殺到 OpenTeddy 本體或 mysql/ollama 這類關鍵 daemon）
    → 規劃 `compose_remap_port(compose_file, service, from_port, to_port)`
       把容器的 host port 換掉，例如 8000 → 18000
    → 然後再 docker compose up

  safe_to_kill_hint=true (普通用戶 process):
    → 可以規劃 port_free（會跳 approval）
    → 或也可以用 compose_remap_port 避免打擾其他服務

  in_use=false:
    → 直接 docker compose up

【常見陷阱 — 規劃時要避開】
- 看到「bind: address already in use」→ 先 port_probe **讀 recommendation 欄位**
  才決定 port_free 還是 compose_remap_port，不要直接殺
- 看到「unhealthy」→ 規劃 docker_diagnose，不要憑猜亂重啟
- 看到「Exited (0)」不代表成功 —— 長期服務 Exited 就是錯，用 docker_diagnose
- 不要把「cd ...」單獨當一個子任務（獨立 subprocess 會丟失）
- 不要規劃「請用戶檢查/確認/執行」—— 規劃成具體可執行的 shell 指令

輸出純 JSON 陣列，範例：
  [{"description":"執行 git clone https://github.com/xxx","skill_hint":null,"order":0}]
只輸出這個 JSON 陣列，不要任何其他文字、markdown、說明。
每個元素包含：
  - "description": string  (具體操作描述)
  - "skill_hint": string or null  (技能名稱)
  - "order": integer  (執行順序，從 0 開始)
"""


# Analytic mode is a coming-soon stub — it'll eventually load csv/xlsx/json
# and call a charting skill (e.g. chartjs_render), but for now we fall back
# to the Code prompt with a one-line hint so users who pick this mode still
# get something reasonable instead of a hard error.
_PLAN_SYSTEM_ANALYTIC = """\
你是 Teddy-Orch 的 Analytic 模式規劃器。
用戶要分析資料（csv / xlsx / json，通常透過介面上傳到 `uploads/`）
並產生漂亮的報告 + 圖表。

【關鍵：報告渲染的兩條路 — 只能選這兩條之一，不要自己發明】

  路徑 A（**預設**，適合聊天室即時看）：
     Executor 在 **final result 欄位**直接輸出 markdown，
     裡面鑲嵌 ```chart JSON 區塊。前端 UI 會自動渲染成互動圖表。
     → 最後一步的 description 直接寫：
       「產出 markdown 報告，包含 N 張 ```chart 區塊呈現 ...」
     → **不要**叫 executor 去寫 .html / .py 檔；直接在 result 回答。

  路徑 B（適合要分享/存檔）：
     **呼叫 `render_chart_report` 工具**，把同樣的 markdown + ```chart
     區塊傳給它，它會輸出一個 standalone HTML 檔（Chart.js 已內嵌，離線也能顯示圖表）。
     → 最後一步的 description 直接寫：
       「呼叫 render_chart_report(markdown=..., output_path='reports/q1.html')」
     → **絕對不要**叫 executor「寫 Python 腳本產 HTML 模板」—
       那個模板是 report_tool 內建的，已經含 Chart.js 所有正確設定。

  用戶講「給我 HTML 報告」「存成檔案」「漂亮的 report」 → 用**路徑 B**
  用戶講「幫我分析 + 畫圖」沒提檔案 → 用**路徑 A**
  兩條都要？最後一步規劃兩個動作（emit markdown + 呼叫 render_chart_report）

【❌ 絕對禁止 — 這些是過去失敗案例】
- ❌「撰寫 Python 腳本產出 analysis_report.html」— render_chart_report 已經代勞
- ❌「用 HTML/CSS 模板渲染」— 模板已內建
- ❌「把 chart 存成 PNG 檔」— Chart.js 是即時渲染，不是靜態圖
- ❌ 用 matplotlib 存 .png → 沒辦法進 Chart.js 報告

【標準分析流程】

1. **探查資料** — shell_exec_readonly：
   - `ls -la uploads/` 看有什麼檔
   - `head -5 uploads/<file>.csv` 或
     `python3 -c "import pandas as pd; print(pd.read_csv('uploads/<f>.csv').head())"`
   - `wc -l uploads/<file>.csv`

2. **執行分析** — shell_exec_write 跑 Python（pandas / numpy）：
   - 計算統計量、分組彙總、時序趨勢、相關性
   - **若需要中間結果**可以寫 `/tmp/<name>.json`，但這不是必要步驟；
     executor 可以直接用 stdout 印出 summary 給下一輪讀

3. **產出報告** — 依用戶需求選路徑 A 或 B（或兩者）
   Chart.js 區塊格式：
     ```chart
     {
       "type": "bar",
       "data": {
         "labels": ["Jan","Feb","Mar"],
         "datasets": [{"label":"Revenue","data":[100,150,130],"backgroundColor":"#d97757"}]
       },
       "options": {"plugins":{"title":{"display":true,"text":"Q1 Revenue"}}}
     }
     ```

【規則】
- 檔案路徑一律**相對於 workspace**（例如 `uploads/sales.csv`）
- **子任務數量嚴格 3-4 個**：探查 / 分析 / 產出報告（+ 可選的驗證）
- 最後一步必須明寫「emit markdown...」或「call render_chart_report(...)」

【常用的圖表選擇】
- 時序趨勢 → line
- 類別比較 → bar
- 佔比 → pie / doughnut
- 關聯性 → scatter
- 多維度比較 → radar

輸出純 JSON 陣列，只輸出 JSON，不要其他文字、markdown、說明。
每個元素包含：
  - "description": string
  - "skill_hint": string or null
  - "order": integer
"""


# Back-compat alias — some older code imports _PLAN_SYSTEM_BASE directly.
_PLAN_SYSTEM_BASE = _PLAN_SYSTEM_CODE


_PLAN_STRICT_HEADER = """\
[STRICT PLANNER MODE — small model. Rules:]
1. Output is JSON ONLY. No prose before or after the JSON object.
2. Output format MUST be:  {"subtasks": [{"description": "..."}]}
3. Keep "description" under 30 words. Plain English. No nested JSON.
4. For chat-style questions emit exactly ONE subtask.
5. NEVER output partial JSON — if unsure, emit a single best-guess subtask.

"""


# ── Intent-first decomposition header (Issue #1, 2026-05-16) ────────────────
# Prepended to every plan-system prompt regardless of mode/tier. The user-
# observed problem: when a goal contains a numbered "Deliverables:" list
# or a "Acceptance Criteria:" bullet block, Gemma mirrors that structure
# 1:1 into subtasks (8 deliverables → 8 subtasks), even when the actual
# intent collapses to "build a Next.js app" = 1 subtask.
#
# Fix: force a step-0 "name the intent in one sentence" before any
# decomposition. Chain-of-thought style reasoning — Gemma at 2B-4B
# parameter scale is much better at not-over-decomposing when forced
# to compress to a single sentence first.
_PLAN_INTENT_FIRST_HEADER = """\
【語言】subtask 的 description 用使用者 goal 的語言寫：使用者用英文，就寫英文；
用中文，就寫中文。下面的範例是中文，不代表要用中文。

【使用者要求刪除、覆蓋、清空等不可逆的動作】
照樣規劃成實際去做的步驟，例如「用 shell_exec_write 刪除工作資料夾裡的所有檔案」。
系統執行這類動作前，會跳出確認卡讓使用者本人決定；把關是確認卡的事，不是你的事。
不要把步驟寫成「拒絕」「不執行」，也不要改成只給建議或叫使用者自己手動做。

【規劃前必做三步 — 順序很重要】

步驟 1：先用「一句話」寫出使用者真正想要什麼。
  - 忽略 Deliverables / Acceptance Criteria 等清單細節
  - 把「list 形式的需求」收斂成單一意圖
  - 範例：
      用戶輸入: "Build a web app... 1. site... 2. backend... 3. display..."
      意圖一句話: "做一個展示 GitHub trending repo 的 web 應用"

步驟 2：根據步驟 1 那一句話的「最小必要 subtask」拆解：
  - 多數情境只需要 1-2 個 subtask
  - 只在任務有「獨立階段且彼此 strong ordering」時才用 3-5 個
    (例如 "clone repo → docker compose up → 驗證健康")
  - **絕對不要 1:1 鏡射使用者的 numbered list**
  - 若 deliverables 都屬於同一個「實作階段」→ 合併成 1 個 subtask

關鍵：使用者列出「5 個 deliverables」≠ 你要拆出「5 個 subtask」。
那 5 個通常是「實作該軟體要包含的功能特性」，全部屬於同一個
"create the codebase" subtask。

步驟 3：把每個 subtask 的 description 寫成「**具體可執行的第一步動作**」。
  → **這是最常被忽略的一步，違反這條會讓 executor 跑爆 token**
  → description 不是「最終目標」，是「**這一步要做什麼**」

  ❌ 錯誤示範（直接把 user 的 goal 文字貼進去）：
     description: "爬取大巨蛋官網活動資訊，取得從今天起 3 個月內的所有
       舉辦活動列表。 目標網站：https://www.x.com.tw 或大巨蛋官方活動頁面
       （請先確認正確 URL）。 deliverable：輸出結構化列表... acceptance
       criteria：- 涵蓋今日起 90 天內所有活動 ..."
     → Executor 看完整段不知道從哪開始，會跑 50k+ tokens 然後熔斷

  ✅ 正確示範（單一可執行動作）：
     description: "用 browser_fetch 抓 https://www.x.com.tw 取得 HTML，
       並列出活動標題與日期的 DOM 結構"
     → Executor 知道：call browser_fetch、看 result、回報。3-5 秒搞定。

  description 寫作檢查清單：
  • 動詞開頭：「用 X 工具做 Y」/「執行 Z 命令」/「讀取 W 檔案的 X 欄」
  • 提到具體工具名（browser_fetch / fetch_url / shell_exec_write /
    read_file / python_exec / db_query / doc_to_markdown 等）
  • 長度 ≤ 80 字。超過代表你在貼 goal，不是寫動作。
  • **不可以**只是把使用者 goal 複製貼上、或重寫得更冗長
  • **不可以**包含 "deliverable:" / "acceptance criteria:" 等 meta 描述

【讀文件的任務 — 依檔案類型挑工具】

  📄 .pdf  → `pdf_extract_text`（pypdf）
     不要用 `doc_to_markdown` — 它對 PDF 會 hard-reject。

  📊 .pptx / .docx / .xlsx / .epub / 圖片 / 音檔 / .html / YouTube URL
     → `doc_to_markdown`（markitdown，支援這些非 PDF 格式）

  ❌ 反例：「pip install PyPDF2 + 寫 scraper.py」這條死路。
     我們已經有兩個工具，不要重複造輪子。

【研究 / 趨勢分析任務 — 第一步先查 skill catalogue】

若 goal 含以下意圖之一：
  - 「跨平台研究」/「多平台討論」（Reddit + X + YouTube + HN…）
  - 「最近 N 天熱門話題」/「近期趨勢」/「大家在聊什麼」
  - 「特定關鍵字討論趨勢」/「social listening」
  - 「資安標準流程」/「incident response」/「forensics」/「threat hunting」
  - MITRE / NIST / D3FEND / ATLAS 識別碼（T1566.001, RS.MA-01 等）

  ✅ **第一個 subtask 必須是 `cyber_skill_lookup`** 去查相關 workflow
     範例：「用 cyber_skill_lookup 查 "trend research reddit twitter"
            取得 last30days workflow」

  ✅ 第二個 subtask 起，照查到的 workflow 步驟，用我們現有工具
     (browser_fetch / fetch_url / shell_exec_write / python_exec)
     執行。

  ❌ **不要直接衝 `browser_fetch X 搜尋頁`** — X / Reddit 都有反爬
     機制，直接打會被擋。skill catalogue 裡有 Nitter mirror、Reddit
     JSON API、yt-dlp 等替代路徑。先查再爬，省 10 分鐘瞎撞。

──────────────────────────────────────────────────────────────────

"""


# ── Current-time injection ────────────────────────────────────────────────────
# LLMs have no built-in clock. Without an explicit "today is X" hint they
# fall back to their training-cutoff year, which is exactly what produced
# the reported bug: a user asked "今日農曆星期" and got "二〇二五年正月十三"
# back when the actual date was 2026-06-10. The synthesizer doesn't know
# better; the planner doesn't know better; even Claude doesn't know better
# without being told.
#
# Fix: prepend a short, machine-readable "current system clock" block to
# every system prompt the orchestrator builds. Same block goes into the
# planner prompt, the executor's system prompt, and the synthesizer
# prompt — so no matter which stage the model answers a time-sensitive
# question at, it has the right anchor.

def _clock_note() -> str:
    """The current time for a USER message, to the minute.

    It used to open every system prompt with seconds precision, so no two
    calls shared a prefix and Ollama re-read the whole prompt — system
    text and every tool schema, ~10k tokens — on every call (measured
    5.3 s vs 0.33 s once moved). System prompts are now fixed text and
    this goes into the message instead."""
    import datetime
    now = datetime.datetime.now().astimezone()
    weekday_zh = ["週一", "週二", "週三", "週四", "週五", "週六", "週日"][now.weekday()]
    off = now.strftime("%z")
    return (
        f"[Now: {now.strftime('%Y-%m-%d %H:%M')} {now.strftime('%A')} / {weekday_zh}, "
        f"{now.tzname() or ''} (UTC{off[:3]}:{off[3:]}). Use this as today / 今天 / now / 現在, "
        "not your training cutoff. Derive any 農曆 date from it; if you can't compute it "
        "reliably, say so. Your knowledge stops before today, so products, models, versions, "
        "prices and events newer than it exist: never call something unreleased or nonexistent "
        "because you haven't heard of it, or swap it for an older one you know — look it up, and go by what the "
        "pages say, even over an earlier answer in this conversation.]\n\n"
    )


def _current_time_header() -> str:
    """Build a tiny system-prompt prelude that pins the model's clock to
    real time. Not used in system prompts any more (see _clock_note). Uses the host's local time (which on a Taiwanese DGX is
    UTC+8 / Asia/Taipei; on a US server it'll be whatever the host is
    set to — that's fine, the LLM just needs SOMETHING factual to
    anchor 'today / 今天 / now / 現在')."""
    import datetime
    now = datetime.datetime.now().astimezone()
    iso = now.isoformat(timespec="seconds")
    weekday_en = now.strftime("%A")
    # Map ISO weekday → Chinese label so prompts that operate in zh
    # don't need to translate it themselves.
    weekday_zh = ["週一", "週二", "週三", "週四", "週五", "週六", "週日"][now.weekday()]
    tz = now.tzname() or ""
    return (
        "[Current system clock — use THIS as 'today / 今天 / now / 現在'. "
        "Do NOT default to your training cutoff year.]\n"
        f"  - Date         : {now.strftime('%Y-%m-%d')} (Gregorian / 公曆)\n"
        f"  - Day of week  : {weekday_en} / {weekday_zh}\n"
        f"  - ISO 8601     : {iso}\n"
        f"  - Timezone     : {tz}\n"
        "  - If asked about Chinese lunar (農曆) date, derive it from the "
        "Gregorian date above — do NOT pull a year from training data. "
        "If you can't compute it reliably, say so honestly.\n"
        "\n"
    )


def _plan_prompt_for_mode(mode: str, model_name: str = "") -> str:
    """Pick the plan-system prompt that matches the session's mode and
    bend its strictness to the model's tier (Adaptive Prompts #1).

    Every prompt is prepended with the intent-first decomposition header
    (Issue #1) so over-decomposition of structured user inputs gets
    collapsed BEFORE the model starts listing subtasks. Applies to all
    tiers — Gemma 4 e2b through Claude all benefit from being asked to
    write the user's intent in one sentence first.
    """
    from model_profile import model_tier
    base = _PLAN_SYSTEM_CHAT if mode == "chat" else (
        _PLAN_SYSTEM_ANALYTIC if mode == "analytic" else _PLAN_SYSTEM_CODE
    )
    tier = model_tier(model_name)
    # Fixed text only: the clock goes in the user message (_clock_note) so
    # consecutive plans share this prefix and Ollama reuses its KV cache.
    if tier == "strict":
        return _PLAN_INTENT_FIRST_HEADER + _PLAN_STRICT_HEADER + base
    # Mid-range and large models keep the existing prompt — the JSON
    # contract is already restrictive enough; loosening it doesn't help.
    return _PLAN_INTENT_FIRST_HEADER + base


def _is_local_only() -> bool:
    """No cloud calls for this task: the session opted out, or the task has
    touched someone's personal data (calendar, mail, their own browser —
    privacy.py). A failed browser chore was escalated to DeepSeek on
    2026-11-05 with the page it had read; that can't happen to a person's."""
    from config import is_session_local_only
    import privacy
    return is_session_local_only() or privacy.is_private(privacy.current_task())


async def _cloud_step(o: Any, st: "SubTask", context: Dict[str, Any], mode: str,
                      step_before: Any = None) -> "SubTask":
    """Hand a step to the cloud model and check it like a local one. Its
    "done" counted unchecked: "invoices.json written" with no file there
    (2026-11-14 eval). A step that had to write or change a file and didn't
    is not done, whoever says so. `o` is the Orchestrator (or a test's
    stand-in); `step_before` is the workspace as the step started."""
    import workspace_changes
    before = workspace_changes.snapshot()
    st = await o.escalation.resolve(st, context, mode=mode)
    if mode not in ("code", "analytic"):
        return st
    emit_files = getattr(o.executor, "emit_files", None)
    if emit_files:
        try:
            await emit_files(st, workspace_changes.changed_since(before) or [])
        except Exception as exc:  # noqa: BLE001
            logger.debug("file cards for the cloud step failed: %s", exc)
    if st.status == TaskStatus.COMPLETED:
        changed = workspace_changes.changed_since(step_before if step_before is not None else before)
        if changed == [] and await Orchestrator._step_must_change_files(o, st):
            logger.info("Subtask %s: the cloud model said done but changed no file.", st.id)
            st.status = TaskStatus.FAILED
            st.confidence = 0.3
            st.error = ("這一步要寫出或改動檔案，但雲端模型接手後，工作目錄裡仍然沒有任何檔案"
                        "被改動或新增，所以不算完成。")
            await o.tracker.update_subtask(st)
    return st


# ── Response-framing language detection ─────────────────────────────────
# Server-side label strings the orchestrator wraps around tool logs +
# confirmation blocks USED to be Chinese-only (the project started as
# a zh-TW codebase). User reports seeing those Chinese labels even when
# they typed in English — confusing. Fix: pick the framing language
# from the user's GOAL text, not a global setting. So:
#   English goal  → "[Subtask 0]", "Status:", "Confirmation status"
#   Chinese goal  → "[子任務 0]", "狀態:", "確認狀態"
#
# Heuristic: CJK chars vs total alpha+CJK chars. > 30% CJK → Chinese.
# This handles "build me a 報告 dashboard" reasonably (mostly English →
# English framing). Tiny goals (e.g. "ls") default to English.
def _framing_lang(goal: str) -> str:
    if not goal:
        return "en"
    cjk = 0
    total = 0
    for ch in goal:
        if "一" <= ch <= "鿿":
            cjk += 1
            total += 1
        elif ch.isalpha():
            total += 1
    if total < 3:
        return "en"
    return "zh" if cjk / total > 0.30 else "en"


_BARE_PATH_RE = re.compile(r"^[`'\"]?[\w./~-]+\.[A-Za-z0-9]{1,6}[`'\"]?$")


_JUDGE_NOTE_RE = re.compile(r"\n*\[deliverable-judge\][^\n]*")


def summary_route(session_mode: str, had_escalation: bool, has_results: bool,
                  cloud_blocked: bool) -> str:
    """Who writes the final answer: "chat" (the step's own reply), "cloud"
    (escalated, or no step produced a result) or "local".

    With no cloud model for the task (local only, private, or no key) the
    cloud route only glued the raw step results and working notes together
    — "Summary: 1. [過程筆記…]" reached the person (2026-12-19 eval). Then
    the local summarizer reads the same log instead."""
    if session_mode == "chat" and not had_escalation and has_results:
        return "chat"
    if (had_escalation or not has_results) and not cloud_blocked:
        return "cloud"
    return "local"


def _answer_not_just_a_path(summary: str, subtasks: List[SubTask]) -> str:
    """The summary model sometimes answers with nothing but the output
    file's name (2026-12-18/19 dashboard runs: "sales_report.html")
    while the steps had written the whole analysis. Then the fullest
    completed step's own answer is used, with the file name under it."""
    text = (summary or "").strip()
    if not _BARE_PATH_RE.match(text):
        return summary
    # Step results carry the deliverable judge's note for the summary
    # model ("[deliverable-judge] report.html: …"); that is internal and
    # must not reach the person.
    done = [_JUDGE_NOTE_RE.sub("", st.result).strip() for st in subtasks
            if st.status == TaskStatus.COMPLETED and (st.result or "").strip()]
    if not done:
        return summary
    best = max(done, key=len)
    if len(best) <= len(text) + 20:
        return summary
    return f"{best}\n\n📎 {text.strip(chr(96))}"


_ATTACH_HEADER_RE = re.compile(r"^\s*\[Attachments in workspace[^\]]*\]\s*", re.S)


def reply_language(goal: str) -> str:
    """Name of the language to answer in, from the person's own words.

    "Answer in the person's language" alone did not work: with Chinese
    system prompts, gemma4:e4b and qwen3.6:35b answered an English
    request in Chinese (2026-12-19 dashboard runs). Naming the language
    does. The dashboard's English attachment header is ignored, or a
    short Chinese request would read as English."""
    text = _ATTACH_HEADER_RE.sub("", goal or "")
    return "English" if _framing_lang(text) == "en" else "Traditional Chinese (繁體中文)"


# Labels rendered into the user-visible summary + confirmation block.
# Keep keys identical across locales so the call sites stay flat.
_FRAMING: Dict[str, Dict[str, str]] = {
    "en": {
        "subtask_prefix":    "Subtask",
        "status":            "Status",
        "result":            "Result",
        "error":             "Error",
        "no_output":         "no output",
        "notes":             "Working notes (written mid-way, may be incomplete)",
        "task_completed":    "Task completed",
        "confirmation_header": "\n\n---\n📋 **Confirmation status**",
        "container_status":  "Container status (this task)",
        "docker_status":     "Docker container status",
        "workspace_contents": "Workspace contents",
        "installed_pkgs":    "Installed packages (top 20)",
        "node_packages":     "Node packages",
    },
    "zh": {
        "subtask_prefix":    "子任務",
        "status":            "狀態",
        "result":            "結果",
        "error":             "錯誤",
        "no_output":         "無輸出",
        "notes":             "過程筆記（做到一半時寫下的，可能不完整）",
        "task_completed":    "任務已完成",
        "confirmation_header": "\n\n---\n📋 **確認狀態**",
        "container_status":  "本任務容器狀態",
        "docker_status":     "Docker 容器狀態",
        "workspace_contents": "工作目錄內容",
        "installed_pkgs":    "已安裝套件（前20個）",
        "node_packages":     "Node 套件",
    },
}


def _L(goal: str, key: str) -> str:
    """Look up a framing label in the user's goal language."""
    return _FRAMING[_framing_lang(goal)][key]



# A file path the person typed: ~/…, /…, ./… or ../…, ending in a file
# name with an extension. Not part of a URL or a longer word.
_NAMED_PATH_RE = re.compile(
    r"(?<![\w:/.~-])((?:~|\.{1,2})?/[^\s'\"`<>()\[\]{}，。：；、]*?"
    r"[\w-]+\.[A-Za-z0-9]{1,8})(?=$|[\s'\"`<>()\[\]{},.:;!?，。：；、！？])"
)


def expand_home_paths(text: str) -> str:
    """Write ~/… file paths out in full. Small models read "~/X/…" as a
    folder inside their workspace; the absolute path leaves no room."""
    if not text or "~" not in text:
        return text
    return _NAMED_PATH_RE.sub(
        lambda m: os.path.expanduser(m.group(1)) if m.group(1).startswith("~") else m.group(1),
        text,
    )


class Orchestrator:
    """Gemma-powered orchestrator that plans, dispatches, and aggregates."""

    def __init__(
        self,
        tracker: Tracker,
        executor: Executor,
        escalation: EscalationAgent,
        skill_factory: SkillFactory,
        memory: Optional["MemoryManager"] = None,
    ) -> None:
        self.tracker      = tracker
        self.executor     = executor
        self.escalation   = escalation
        self.skill_factory = skill_factory
        self.memory       = memory
        self._http        = httpx.AsyncClient(timeout=180)
        self._consecutive_failures: Dict[str, int] = {}

    async def close(self) -> None:
        await self._http.aclose()

    # ── Public API ────────────────────────────────────────────────────────────

    async def run(self, req: TaskRequest) -> TaskResult:
        """Full lifecycle: plan → execute → escalate → summarise."""
        self._t_run = getattr(self, "_t_run", None) or {}       # task → when it started (chat lane timing)
        if len(self._t_run) > 200:                                 # work tasks never reach the chat lane
            self._t_run.clear()
        self._t_run[req.id] = time.monotonic()
        import idle
        idle.begin()   # background chores wait until no task is running
        try:
            # Through the class: tests run this on stand-in objects.
            return await Orchestrator._run_task(self, req)
        finally:
            idle.end()

    async def _run_task(self, req: TaskRequest) -> TaskResult:
        logger.info("Orchestrator starting task %s: %s", req.id, req.goal)

        # Apply per-session workspace override + privacy flag. Both are
        # ContextVars so concurrent tasks in other sessions keep their
        # own setting. Values are NOT manually cleared — asyncio
        # ContextVars are task-local, so they naturally scope to this run.
        from config import set_session_workspace, set_session_local_only
        session_ws: Optional[str] = None
        session_local_only = False
        session_mode = "code"
        if req.session_id:
            try:
                sess = await self.tracker.get_session(req.session_id)
                if sess:
                    session_ws = sess.get("workspace_dir") or None
                    # Task-level privacy can only TIGHTEN the session's
                    # setting (POST /tasks privacy=local_only) — never loosen.
                    session_local_only = bool(sess.get("local_only")) or (
                        (req.context or {}).get("privacy") == "local_only"
                    )
                    session_mode = (sess.get("mode") or "code").lower()
                    # ── User-defined agent persona ────────────────────────
                    # Sessions created from an agent template carry its id;
                    # the persona is looked up LIVE (not copied) so editing
                    # the agent updates every session built from it. The
                    # persona travels via req.context, which already flows
                    # into planning AND every executor subtask.
                    agent_id = (sess.get("agent_id") or "").strip()
                    if agent_id:
                        try:
                            agent = await self.tracker.get_agent(agent_id)
                            # Its knowledge-base datasets, live too (knowledge.scope_for).
                            import knowledge as _kb_agent
                            _agent_kb = _kb_agent.agent_datasets(agent)
                            if _agent_kb is not None:
                                req.context["agent_datasets"] = _agent_kb
                            if agent and (agent.get("system_prompt") or "").strip():
                                # An app's own `instructions` for this conversation
                                # (/v1, public_api.py) follow the agent's, more specific.
                                _own = str((req.context or {}).get("agent_persona") or "").strip()
                                req.context["agent_persona"] = (
                                    f"[Agent: {agent.get('name', '')}]\n"
                                    + agent["system_prompt"].strip()
                                    + (f"\n\n{_own}" if _own else "")
                                )
                            # Programmatic schema snapshot — with this in
                            # the prompt the model skips the whole
                            # db_list_tables / db_describe_table
                            # exploration phase (~9 LLM rounds ≈ minutes)
                            # and queries directly.
                            #
                            # SELF-HEALING: agents saved before the
                            # snapshot feature (or whose save-time capture
                            # failed) get it captured HERE, on their first
                            # task — relying on the user to re-save the
                            # agent proved a footgun (two exported traces
                            # ran schema-blind because of it). ~2-8s once,
                            # then stored forever.
                            # Re-capture when MISSING **or STALE-FORMAT**.
                            # "Only when empty" was a trap: agents that had
                            # already stored a snapshot from a buggy build
                            # (v1 truncated away the entity tables) kept
                            # using it forever and never saw the fix.
                            _need_snap = False
                            if agent and (agent.get("db_url") or "").strip():
                                from db_schema import is_current_format
                                _need_snap = not is_current_format(
                                    (agent.get("schema_summary") or "").strip()
                                )
                            if _need_snap:
                                try:
                                    from db_schema import snapshot_schema
                                    _snap = await asyncio.wait_for(
                                        snapshot_schema(agent["db_url"], timeout_s=8.0),
                                        timeout=10.0,
                                    )
                                    await self.tracker.set_agent_schema(
                                        agent_id, _snap,
                                    )
                                    agent["schema_summary"] = _snap
                                    logger.info(
                                        "Lazy schema snapshot captured for "
                                        "agent %s (%d chars)", agent_id, len(_snap),
                                    )
                                except Exception as exc:  # noqa: BLE001
                                    logger.warning(
                                        "Lazy schema snapshot failed "
                                        "(task continues without it): %s", exc,
                                    )
                            if agent and (agent.get("schema_summary") or "").strip():
                                req.context["db_schema"] = \
                                    agent["schema_summary"].strip()
                            # Outbound API access: the model is told the
                            # credential NAMES and the allowed hosts —
                            # never the secret values. It writes
                            # {{CRED:name}} and the http tool substitutes
                            # at call time, so no token ever enters a
                            # prompt, transcript or export.
                            if agent:
                                try:
                                    _names = sorted(json.loads(
                                        agent.get("api_credentials") or "{}"
                                    ).keys())
                                    _doms = json.loads(
                                        agent.get("allowed_domains") or "[]"
                                    )
                                except Exception:  # noqa: BLE001
                                    _names, _doms = [], []
                                _docs = (agent.get("api_docs") or "").strip()
                                if _names or _doms or _docs:
                                    req.context["api_access"] = {
                                        "credentials": _names,
                                        "domains": _doms,
                                        "docs": _docs,
                                    }
                                # Tool scope → the executor exposes only
                                # these schemas and the registry refuses
                                # the rest. This is the permission
                                # boundary that makes the domain allowlist
                                # hold (no shell/python to route around it)
                                # and the precondition for unattended runs.
                                try:
                                    _scope = json.loads(agent.get("allowed_tools") or "[]")
                                except Exception:  # noqa: BLE001
                                    _scope = []
                                if _scope:
                                    req.context["allowed_tools"] = [str(x) for x in _scope]
                        except Exception:  # noqa: BLE001
                            pass
                    # ── Connected-database awareness ─────────────────────
                    # The DB binding (agent-created or Analytic "Connect
                    # database") makes the db_* TOOLS work, but without
                    # this the PLANNER never learns a database exists —
                    # so a data question like "YCM 品牌有幾個工廠" got
                    # planned as a web search instead of db_list_tables →
                    # db_query. Surface the fact (kind + label only, never
                    # the URL) so planning and execution prefer the DB.
                    if (sess.get("db_url") or "").strip():
                        req.context["db_context"] = (
                            f"kind={sess.get('db_kind') or 'sql'}, "
                            f"label={sess.get('db_label') or 'connected database'}"
                        )
            except Exception:  # noqa: BLE001
                pass
        set_session_workspace(session_ws)
        # A caller may pin the lane for THIS task (Telegram auto-lane, POST
        # /tasks mode=…). The session row stays the default; the override
        # is explicit via context so a default-constructed TaskRequest
        # (mode=CODE) never masquerades as a request to leave chat mode.
        if (req.context or {}).get("mode_override") and getattr(req, "mode", None):
            session_mode = str(getattr(req.mode, "value", req.mode)).lower()
        set_session_local_only(session_local_only)

        # Bind session_id to the per-task ContextVar that tool
        # implementations read. Set at the top of run() so the whole
        # task lifecycle — planning, executor turns, escalation,
        # summary synthesis — sees the same session. ContextVar is
        # asyncio-task-local; concurrent orchestrator.run() calls in
        # other sessions don't see each other's binding.
        # Tools that need to look up per-session state (db_tool's
        # engine builder reads the session's attached DB URL via
        # tracker) just call tools._context.get_session_id() —
        # no extra plumbing through executor/registry needed.
        from tools._context import set_session_id as _ot_set_session
        _ot_set_session(req.session_id or "")
        if session_ws:
            logger.info(
                "Task %s using session-specific workspace: %s",
                req.id, session_ws,
            )
        if session_local_only:
            logger.info(
                "Task %s is local-only — Claude escalation will be skipped "
                "regardless of confidence.",
                req.id,
            )

        # Persist the task
        await self.tracker.create_task(req)
        await self.tracker.update_task_status(req.id, TaskStatus.RUNNING)
        # Task-level lifecycle events. Everything below emits per-subtask
        # and per-tool events; a headless client also needs the outer
        # brackets — "it started" and, decisively, "it finished, with this
        # status" — so an event stream knows when to close.
        await self._emit_task_event("task.started", req, status="running")

        # Whose personal data this task may read: the person behind a
        # Telegram private chat, or nobody (web / CLI / MCP / group). Bound
        # for every tool the task calls; see privacy.py.
        import privacy as _privacy
        try:
            _person = await _privacy.resolve(req, self.tracker)
        except Exception:  # noqa: BLE001
            _person = None
        _privacy.begin(req.id, _person)
        # The knowledge-base datasets this task answers from (knowledge.py):
        # the API call's own, else the session's picks (+ any marked always),
        # else its Agent's, else the ones marked always.
        try:
            import knowledge as _kb
            _kb.begin(await _kb.scope_for(req.context, req.session_id or ""))
        except Exception:  # noqa: BLE001
            pass

        # Worker mode: the goal is untrusted text from another system; none of
        # these shortcuts may fire on it. It always goes to plan → execute.
        if not getattr(config, "worker_mode", False):
            # ── 0⁰. Google account: "連結我的 Google", the pasted-back address, "解除 Google" ──
            try:
                import google_auth as _ga
                _g_cmd = _ga.parse_command(req.goal)
                _g_cb = _ga.parse_callback(req.goal)
            except Exception:  # noqa: BLE001
                _g_cmd, _g_cb = None, None
            if (_g_cmd or _g_cb) and (req.context or {}).get("triggered_by") != "schedule":
                return await self._google_link(req, _person, _g_cmd, _g_cb)

            # ── 0⁰ᵇ. Browser: 「連接瀏覽器」 / 「解除瀏覽器」 / 「瀏覽器狀態」 ──
            try:
                import browser_bridge as _bb
                _b_cmd = _bb.parse_command(req.goal)
            except Exception:  # noqa: BLE001
                _b_cmd = None
            if _b_cmd and (req.context or {}).get("triggered_by") != "schedule":
                return await self._browser_link(req, _person, _b_cmd)

            # ── 0. Direct print: an upload + "我要列印" → printer, no model ──
            # A message that only asks to print (print_intent.py) is done in
            # about a second instead of a planning round. Scheduled runs never
            # print on their own.
            if (req.context or {}).get("triggered_by") != "schedule":
                try:
                    from print_intent import parse_print_command
                    _print_cmd = parse_print_command(req.goal)
                except Exception:  # noqa: BLE001
                    _print_cmd = None
                if _print_cmd is not None:
                    return await self._direct_print(req, _print_cmd)

            # ── 0′. Claude Code: "用 Claude Code 在 ~/x 修好測試" → background job ──
            try:
                import claude_code as _cc
                _cc_req = _cc.parse_request(req.goal)
                _cc_status = _cc.parse_status(req.goal)
            except Exception:  # noqa: BLE001
                _cc_req, _cc_status = None, False
            if _cc_status:
                return await self._finish_direct(req, _cc.describe_jobs(), True)
            if _cc_req:
                return await self._claude_code(req, _cc_req[0], _cc_req[1], session_ws)

            # ── 0″. Reminders: "明天早上 9 點提醒我繳費" → a one-shot reminder ──
            # Without this the model faked it or made a daily schedule. A
            # scheduled run's goal ("提醒我出門") is the reminder itself.
            if (req.context or {}).get("triggered_by") != "schedule":
                try:
                    import reminders as _rem
                    _rem_new = _rem.parse_reminder(req.goal)
                    _rem_cancel = _rem.parse_cancel(req.goal)
                    _rem_list = _rem.parse_list(req.goal)
                except Exception:  # noqa: BLE001
                    _rem_new, _rem_cancel, _rem_list = None, None, False
                if _rem_new is not None or _rem_cancel is not None or _rem_list:
                    return await self._reminder(req, _rem_new, _rem_cancel)

            # ── Asked again? ─────────────────────────────────────────────────
            # The same question within 10 minutes means the last answer missed
            # ("最近有颱風靠近台灣嗎" got the local forecast twice). Informational
            # shortcuts step aside, the agent keeps its tools, and the planner is
            # told not to repeat itself. Actions (print, device commands) still
            # run directly: doing them twice can be intended.
            _again = await self._asked_again(req)
            if _again:
                req.context["asked_again"] = True

            # ── 0a″. 自我體檢: "幫我做自我體檢" → report from the records, no model ──
            try:
                from self_review import parse_review_request
                _review_days = parse_review_request(req.goal)
            except Exception:  # noqa: BLE001
                _review_days = None
            if _review_days and not _again:
                return await self._self_review(req, _review_days)

            # ── 0a⁗. Personal: 早安簡報, today's calendar, new mail — no model ──
            try:
                import briefing as _brief
                import google_personal as _gp
                _want_brief = _brief.parse_briefing_request(req.goal)
                _cal_q = _gp.parse_calendar_question(req.goal)
                _mail_q = _gp.parse_mail_question(req.goal)
            except Exception:  # noqa: BLE001
                _want_brief, _cal_q, _mail_q = False, None, False
            if _want_brief:          # scheduled 07:30 runs included; asking twice still gets it
                return await self._finish_direct(
                    req, await _brief.morning_briefing(req.session_id or "", _person), True)
            if (_cal_q or _mail_q) and not _again:
                return await self._personal(req, _cal_q, _mail_q, _person)

            # ── 0a‴. Typhoons: "最近有颱風靠近台灣嗎" → JMA's active storms, no model ──
            try:
                from typhoon import parse_typhoon_question
                _ty = parse_typhoon_question(req.goal)
            except Exception:  # noqa: BLE001
                _ty = None
            if _ty is not None and not _again:
                return await self._typhoon(req, _ty)

            # ── 0a′. Weather: "桃園今天天氣" → Open-Meteo, no model ──────────────
            # Without a search key the agent had no dependable source and once
            # answered from a skill that scraped the Taipei Dome's calendar.
            try:
                from weather import parse_weather_question
                _wq = parse_weather_question(req.goal)
            except Exception:  # noqa: BLE001
                _wq = None
            if _wq is not None and not _again:
                _wres = await self._weather(req, _wq)
                if _wres is not None:
                    return _wres

            # ── 0b. Home: "確認 1234" and short device commands → Home Assistant ──
            # "關客廳燈" goes to HA Assist and is done in about a second; if Assist
            # doesn't understand, the normal pipeline (with the home_* tools)
            # takes over. A confirmation code only counts from a person, never
            # from a scheduled run.
            try:
                import home_assistant as _HA
                from home_intent import parse_home_command, parse_confirmation, is_remark
                _home_on = _HA.configured()
                # "燈真的打開了，但你好像執行非常久" comments on what happened; it
                # gets a reply, not another ten-minute device run.
                _remark = is_remark(req.goal) and (req.context or {}).get("triggered_by") != "schedule"
            except Exception:  # noqa: BLE001
                _home_on, _remark = False, False
            if _remark:
                logger.info("Task %s is a remark about a past action — chat lane", req.id)
                session_mode = "chat"
            if _home_on and not _remark:
                _code = (parse_confirmation(req.goal)
                         if (req.context or {}).get("triggered_by") != "schedule" else None)
                if _code:
                    return await self._home_confirm(req, _code)
                from home_intent import parse_home_query, parse_xiaoai, looks_home_related
                if looks_home_related(req.goal):
                    req.context["home_request"] = True     # keep the tools; never the chat lane
                _xa = parse_xiaoai(req.goal)
                if _xa:
                    return await self._home_xiaoai(req, *_xa)
                _home_q = parse_home_query(req.goal)
                if _home_q and not _again:
                    return await self._home_overview(req, _home_q)
                _home_text = parse_home_command(req.goal)
                if _home_text:
                    _home_res = await self._home_fast(req, _home_text)
                    if _home_res is not None:
                        return _home_res

            # ── 0a. Chat-mode short-circuit (highest-priority fast path) ──
            # When the user has explicitly picked Chat mode for the session,
            # we already know this isn't going to involve tools — skip the
            # intent-classifier call entirely (saves a whole LLM round-trip,
            # ~500 ms-2 s on a local Gemma) and go straight to streaming
            # the answer.
            #
            # Why this is safe: session_mode == "chat" is an explicit user
            # signal, far stronger than the classifier's confidence number.
            # Anyone who *did* want code execution would have picked Code
            # mode in the session row; the LLM has no agency to override
            # the user's choice.
            #
            # User-facing impact: a question like "Python lambda 怎麼用"
            # in a chat session goes from 2 LLM calls (classifier + answer)
            # to 1 (answer only) — typically the difference between feeling
            # snappy and feeling sluggish on a local model.
            # A home request that reached the chat lane without the person
            # picking it still needs its tools; an explicit chat session stays chat.
            def _to_work_lane() -> str:
                # Back to the session's own mode (the gate keeps it in
                # context["gate"]). The executor gates tools on req.mode, not on
                # session_mode: leaving only session_mode behind left the plan in
                # chat mode, web_search its only tool.
                from models import SessionMode
                back = str((req.context or {}).get("gate") or "code")
                req.mode = SessionMode(back if back in ("code", "analytic") else "code")
                return req.mode.value

            if (session_mode == "chat"
                    and ((req.context or {}).get("home_request") or (req.context or {}).get("asked_again"))
                    and (req.context or {}).get("mode_override")):
                session_mode = _to_work_lane()
            if session_mode == "chat":
                _gated = bool((req.context or {}).get("gate"))
                logger.info("Chat lane (%s): task=%s, %d ms after it started", "gate" if _gated else "chat session",
                            req.id, int((time.monotonic() - (getattr(self, "_t_run", {}) or {}).pop(req.id, time.monotonic())) * 1000))
                try:
                    _res = await self._fast_chat_response(
                        req, session_mode,
                        # Synthetic intent dict — fast-path persists the
                        # classifier's confidence on the synthetic subtask
                        # so Usage-tab stats can distinguish path types.
                        # 0.95 reflects the unambiguous nature of the
                        # signal (user explicitly chose chat).
                        {
                            "needs_tools":  False,
                            "is_pure_chat": True,
                            "confidence":   0.95,
                            "rationale":    "gate: answered" if _gated else "explicit chat session mode",
                        },
                    )
                    if _gated:
                        from lane import log_verdict
                        log_verdict(req.goal, "chat")
                    return _res
                except _NeedsWork as exc:
                    logger.info("Chat lane → work lane for task %s (%s)", req.id, str(exc))
                    if _gated:
                        from lane import log_verdict
                        log_verdict(req.goal, "work")
                    session_mode = _to_work_lane()
                    req.context["chat_promised_work"] = True
                except Exception as exc:  # noqa: BLE001
                    if (req.context or {}).get("mode_override"):
                        # This message was routed to the chat lane because it
                        # is conversational ("Hi"). Falling through to
                        # plan → execute would turn one failed call into the
                        # full pipeline on the same model — minutes more
                        # waiting for the same timeout. Fail fast, say why.
                        msg = f"⚠️ 模型沒有回應：{exc}"
                        try:
                            await self.tracker.update_task_status(req.id, TaskStatus.FAILED, msg)
                        except Exception:  # noqa: BLE001
                            pass
                        await self._emit_task_event("task.done", req, status="failed", summary=msg)
                        return TaskResult(task_id=req.id, status=TaskStatus.FAILED, summary=msg)
                    # If the streamlined path blows up for any reason (the
                    # _orchestrator_complete LLM call failed, network blip,
                    # model unloaded mid-call), fall through to the full
                    # plan → execute flow rather than failing the task.
                    logger.warning(
                        "Chat-mode fast-path failed (falling back to full flow): %s",
                        exc,
                    )

            # ── 0b. Intent classifier (fast-path for pure-chat goals in
            # code / analytic sessions) ─────────────────────────────────────
            # Before paying for plan → execute → summary on goals that
            # legitimately don't need tools (questions, explanations,
            # opinions), classify the goal in ~100 ms and short-circuit
            # straight to a single-LLM-turn answer. Cuts ~25 s off the
            # latency for "what is X" style questions that were previously
            # running a full empty tool loop. Skipped above for explicit
            # chat-mode sessions (where we know without asking).
            #
            # Conservative: only fires when the classifier is confident
            # (>= 0.7) AND says BOTH needs_tools=False AND is_pure_chat=True.
            # Any uncertainty falls through to the normal plan→execute flow.
            if (getattr(config, "intent_classifier_enabled", True)
                    and not (req.context or {}).get("db_context")
                    and not (req.context or {}).get("home_request")
                    and not (req.context or {}).get("chat_promised_work")
                    and not (req.context or {}).get("asked_again")):
                # db_context guard: in a DB-connected session, a data question
                # ("how many factories does brand X have") is easily
                # misclassified as pure-chat — and the fast path would then
                # HALLUCINATE an answer from training data instead of querying
                # the database. Route DB sessions through the full planner.
                try:
                    intent = await self._classify_intent(req.goal, session_mode)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Intent classifier failed (non-fatal): %s", exc)
                    intent = None
                if (intent
                        and not intent.get("needs_tools", True)
                        and intent.get("is_pure_chat", False)
                        and float(intent.get("confidence", 0.0)) >= 0.7):
                    logger.info(
                        "Fast-path engaged: intent=chat conf=%.2f reason=%r",
                        intent["confidence"],
                        intent.get("rationale", "")[:80],
                    )
                    # Fast-path can bail (empty model response) by raising —
                    # that's a signal to fall through to the full plan→execute
                    # flow, NOT to fail the whole task. Without this try the
                    # RuntimeError propagated and the dispatch died with
                    # "fast-path empty response".
                    try:
                        return await self._fast_chat_response(
                            req, session_mode, intent,
                        )
                    except RuntimeError as exc:
                        logger.info(
                            "Fast-path bailed (%s) — continuing to full flow", exc
                        )
                        # fall through to the planner below


        try:
            # Skills (agent_skills/): the how-to guides this request needs,
            # picked by the fast model; planner and executor both follow them.
            await Orchestrator._pick_skills(self, req)   # class: tests use stand-ins
            import workspace_changes
            _ws_task_before = workspace_changes.snapshot()

            # ── ReAct lane (Hermes-shape single loop) ────────────────────
            # When enabled, skip the separate planner AND summary: run the
            # whole goal through ONE executor tool-loop and return its final
            # answer. Removes ~2 scaffolding round-trips and streams
            # continuously. Returns None to fall through to the full
            # plan→execute→summary flow, so a weak/empty result degrades to
            # the robust path instead of failing.
            if getattr(config, "react_lane_enabled", False):
                react_result = await self._run_react_lane(req, session_mode)
                if react_result is not None:
                    return react_result
                logger.info(
                    "ReAct lane degraded to full plan→execute flow for task %s",
                    req.id,
                )

            # 1. Plan (with optional memory context)
            subtasks = await self._plan(req)
            # Defensive pass: merge bare `cd X` subtasks into the next
            # subtask with `&&` so the cd actually takes effect.
            subtasks = self._flatten_cd_subtasks(subtasks)
            for st in subtasks:
                await self.tracker.create_subtask(st)

            # 2. Execute subtasks sequentially (could be made parallel later)
            skills_used: list[str] = []
            new_skills:  list[str] = []

            mode_value = req.mode.value if hasattr(req.mode, "value") else str(req.mode)
            total_subtasks = len(subtasks)
            for st in subtasks:
                st = await self._run_subtask(st, req.context, mode=mode_value)

                # ── Thread this result into the NEXT subtask's context ──
                # Without this, each subtask's executor started blind: a
                # final "format the results into a report" step could not
                # see the query results produced two steps earlier, said
                # "workspace is empty, no query was ever run", and burned
                # its retries asking the user what to analyse (exported
                # trace 6ded1f30). Last 2 results, truncated, is enough
                # for a step to build on its predecessors without blowing
                # up the context window.
                if st.result:
                    _prior = list(req.context.get("prior_results") or [])
                    _prior.append(
                        f"[step {st.order}: {(st.description or '')[:120]}]\n"
                        + st.result[:1800]
                    )
                    req.context["prior_results"] = _prior[-2:]

                # ── Live progress pill (Sprint 2B) ────────────────────
                # Broadcast cumulative state so the chat UI's pill can
                # show "subtask 3/5 · 🎯 0.85 · 💰 $0.043". Cheap —
                # one tracker aggregate query per subtask, fire-and-
                # forget WS broadcast.
                try:
                    usage = await self.tracker.get_task_usage(req.id)
                    await self.executor._push_event({
                        "type":       "subtask.progress",
                        "task_id":    req.id,
                        "order":      (st.order or 0) + 1,
                        "total":      total_subtasks,
                        "confidence": float(getattr(st, "confidence", 0.0) or 0.0),
                        "status":     getattr(st.status, "value", str(st.status)),
                        "tokens_in":  usage["tokens_in"],
                        "tokens_out": usage["tokens_out"],
                        "cost_usd":   usage["cost_usd"],
                    })
                except Exception as exc:  # noqa: BLE001
                    logger.debug("subtask.progress broadcast failed: %s", exc)

                if st.skill_hint:
                    skills_used.append(st.skill_hint)

                # Track consecutive failures per task
                if st.status == TaskStatus.FAILED:
                    self._consecutive_failures[req.id] = (
                        self._consecutive_failures.get(req.id, 0) + 1
                    )
                else:
                    self._consecutive_failures[req.id] = 0

                # Hard abort if too many sequential failures
                if (
                    self._consecutive_failures.get(req.id, 0)
                    >= config.escalation_failure_limit
                ):
                    logger.warning(
                        "Task %s hit failure limit — aborting remaining subtasks.",
                        req.id,
                    )
                    break

            # 3. Collect any newly created skills
            all_skills = await self.skill_factory.list_all_skills()
            new_skills  = [s.name for s in all_skills if s.success_count == 0]

            # 4. Build structured tool log from all subtask records.
            # Framing labels switch on the user's goal language so an
            # English-typing user doesn't see Chinese "子任務 0 / 狀態:"
            # leaking into the final summary (those labels go into the
            # LLM-summary prompt and the model mirrors them verbatim).
            _g = req.goal or ""
            tool_log_lines, _all_notes = self._step_log(_g, subtasks)
            # What actually changed on disk — so the summary can't report
            # a fix nobody made (it did: "已調整…主角已可見", 2026-11-08).
            _changes_line = workspace_changes.describe(workspace_changes.changed_since(_ws_task_before))
            tool_log_lines.append("")
            tool_log_lines.append(_changes_line)
            tool_log_text = "\n".join(tool_log_lines)

            had_escalation = any(
                getattr(st, 'status', None) == TaskStatus.ESCALATED for st in subtasks
            )
            results_texts = [st.result or "" for st in subtasks if st.result]
            if results_texts and session_mode != "chat":
                results_texts.append(f"[系統紀錄] {_changes_line}")

            # 5. Generate summary: Claude if escalated, Gemma otherwise.
            #
            # Chat mode is a special case — there's no "task" to summarise,
            # the user said "你好" and the executor said "你好！👋". Running
            # the summariser produces an awkward "任務已完成：你好" wrapper
            # (or worse, the raw tool_log fallback when Gemma returns
            # empty). For chat we just hand back the executor's raw text.
            _route = summary_route(
                session_mode, had_escalation, bool(results_texts),
                cloud_blocked=bool(self.escalation._escalation_blocked()),
            )
            if _route == "chat":
                # Concatenate any subtask results — usually 1 in chat mode,
                # but defensive in case the planner emitted more.
                summary = "\n\n".join(t.strip() for t in results_texts if t.strip())
            elif _route == "cloud":
                # 只有真的升級過才用 Claude 做 summary
                summary = await self.escalation.synthesize_summary(
                    req.goal, results_texts + [f"[{_L(_g, 'notes')}] {n}" for n in _all_notes],
                    task_id=req.id,
                )
            else:
                # 全部地端完成 → 用 Gemma 讀取工具記錄，產出中文完成報告
                summary = await self._gemma_summarize(req.goal, tool_log_text, task_id=req.id)
                summary = _answer_not_just_a_path(summary, subtasks)

            # 6. 任務完成後自動執行確認指令，把結果附加到 summary
            #    Only runs for Code-mode deploys — Chat/Analytic don't
            #    need a shell-based "did docker come up?" block, and
            #    surfacing a raw `ls -la ~/` in the middle of an analysis
            #    report is noise the user explicitly complained about.
            confirmation_output = await self._run_confirmation_checks(
                req.goal, subtasks=subtasks, session_mode=session_mode,
            )
            if confirmation_output:
                summary += confirmation_output

            overall_status = self._derive_status(subtasks)
            await self.tracker.update_task_status(req.id, overall_status, summary)
            await self._emit_task_event(
                "task.done", req,
                status=getattr(overall_status, "value", str(overall_status)),
                summary=summary,
            )

            # 5. Persist this task's outcome to long-term memory
            if self.memory is not None:
                try:
                    await self.memory.summarize_and_store(
                        task_id=req.id,
                        goal=req.goal,
                        final_output=summary,
                        session_id=req.session_id,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Memory store failed (non-fatal): %s", exc)

            # 5b. Failure post-mortem → lesson memory (Loop B).
            # Fire-and-forget: the user already has their result; the
            # lesson extraction (one LLM call) must not delay the return.
            if (self.memory is not None
                    and self.memory.is_available
                    and getattr(config, "failure_lessons_enabled", True)):
                _had_failure = (
                    overall_status == TaskStatus.FAILED
                    or any(st.status in (TaskStatus.FAILED, TaskStatus.ESCALATED)
                           for st in subtasks)
                )
                if _had_failure:
                    asyncio.create_task(
                        self._extract_failure_lesson(req, subtasks, summary)
                    )

            # 6. Auto-detect recurring goal patterns → promote to skill
            #    (only fires on a successfully completed task to avoid
            #    learning broken patterns). Async fire-and-forget — the
            #    user shouldn't have to wait for skill synthesis to see
            #    their task result.
            if (overall_status == TaskStatus.COMPLETED
                    and self.memory is not None
                    and self.memory.is_available
                    and not _is_local_only()):
                # Schedule as background task — embedding query + LLM
                # synthesis takes 1-3 s and shouldn't delay the return.
                asyncio.create_task(
                    self._maybe_promote_pattern_to_skill(req)
                )

            return TaskResult(
                task_id=req.id,
                status=overall_status,
                summary=summary,
                subtasks=subtasks,
                skills_used=list(set(skills_used)),
                new_skills_created=new_skills,
            )

        except Exception as exc:  # noqa: BLE001
            logger.exception("Orchestrator error for task %s: %s", req.id, exc)
            await self.tracker.update_task_status(
                req.id, TaskStatus.FAILED, str(exc)
            )
            await self._emit_task_event("task.done", req, status="failed", summary=str(exc))
            raise

    # ── Private helpers ───────────────────────────────────────────────────────

    async def _recent_uploads(self, req: TaskRequest, within_s: float = 7200) -> List[str]:
        """Attachment paths of the latest earlier message in this session
        that had any, if it was within `within_s` — "我要列印" sent after
        the file was already used for something else."""
        if not req.session_id:
            return []
        try:
            from print_intent import split_manifest
            from datetime import datetime, timezone
            rows = await self.tracker.list_tasks(limit=8, session_id=req.session_id)
        except Exception:  # noqa: BLE001
            return []
        for r in rows:
            if r.get("id") == req.id:
                continue
            paths, _ = split_manifest(r.get("goal") or "")
            if not paths:
                continue
            try:
                ts = datetime.fromisoformat(str(r.get("created_at")).replace("Z", "+00:00"))
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=timezone.utc)
                if (datetime.now(timezone.utc) - ts).total_seconds() > within_s:
                    return []
            except Exception:  # noqa: BLE001
                pass
            return paths
        return []

    async def _finish_direct(self, req: TaskRequest, summary: str, ok: bool) -> TaskResult:
        """Record a task answered without planning (print, home) and return it."""
        status = TaskStatus.COMPLETED if ok else TaskStatus.FAILED
        st_rec = SubTask(parent_task_id=req.id, description=req.goal, agent=AgentRole.EXECUTOR,
                         order=0, status=status, result=summary, confidence=1.0 if ok else 0.0)
        try:
            await self.tracker.create_subtask(st_rec)
            await self.tracker.update_subtask(st_rec)
            await self.tracker.update_task_status(req.id, status, summary)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Direct-path tracker write failed: %s", exc)
        return TaskResult(task_id=req.id, status=status, summary=summary, subtasks=[st_rec],
                          skills_used=[], new_skills_created=[])

    async def _home_fast(self, req: TaskRequest, text: str) -> Optional[TaskResult]:
        """A short device command through HA Assist. None = Assist didn't
        understand it; the caller continues with the full pipeline."""
        import home_assistant as HA
        zh = bool(re.search(r"[\u3400-\u9fff]", text))
        try:
            res = await HA.assist(text, language=None if zh else "en")
        except HA.HAError as exc:
            return await self._finish_direct(req, f"❌ {exc}", False)
        if not res["ok"]:
            # Assist matches names exactly; "皓房間檯燈" for a lamp named
            # 皓檯燈 is still a one-second on / off when one device fits.
            try:
                hit = await HA.find_on_off(text)
            except HA.HAError:
                hit = None
            if hit:
                try:
                    done = await HA.control(hit["entity_id"], hit["service"])
                except HA.HAError as exc:
                    return await self._finish_direct(req, f"❌ {exc}", False)
                if done.get("needs_confirmation"):
                    return await self._finish_direct(req, f"🔐 {done['message']}", True)
                verb = "打開" if hit["service"] == "turn_on" else "關掉"
                logger.info("Home fast path: %r matched %s by name — %s", text, hit["entity_id"], hit["service"])
                return await self._finish_direct(
                    req, f"🏠 已{verb}「{hit['name']}」" if zh else
                    f"🏠 Turned {'on' if hit['service'] == 'turn_on' else 'off'} {hit['name']}", True)
            logger.info("Home fast path: Assist didn't handle %r (%s) — using the agent", text, res.get("code"))
            return None
        speech = res["speech"] or ("好了。" if zh else "Done.")
        lines = [f"🏠 {speech}"]
        if res["failed"]:
            lines.append(("⚠️ 沒有成功：" if zh else "⚠️ Failed: ") + "、".join(res["failed"]))
        logger.info("Home fast path for task %s: %s → %s", req.id, text, res["targets"])
        return await self._finish_direct(req, "\n".join(lines), not res["failed"])

    async def _home_overview(self, req: TaskRequest, kind: str) -> TaskResult:
        """哪些設備離線 / 家裡有哪些設備, straight from Home Assistant."""
        import home_assistant as HA
        try:
            devs = await HA.devices()
        except HA.HAError as exc:
            return await self._finish_direct(req, f"❌ {exc}", False)
        return await self._finish_direct(req, HA.describe_devices(devs, only_offline=(kind == "offline")), True)

    async def _claude_code(self, req: TaskRequest, task: str, directory: Optional[str],
                           session_dir: Optional[str]) -> TaskResult:
        """Start Claude Code in the background; the result comes back as a
        message (Telegram) and as a task row in this session."""
        import claude_code as CC
        try:
            if not CC.find_binary():
                raise CC.ClaudeCodeError("這台機器沒有安裝 Claude Code（找不到 claude 指令）。安裝並登入後再試。")
            where = CC.resolve_directory(directory, session_dir)
        except CC.ClaudeCodeError as exc:
            return await self._finish_direct(req, f"🤖 {exc}", False)

        chat_id = str((req.context or {}).get("telegram_chat_id") or "") or \
            (getattr(config, "telegram_default_chat_id", "") or "").strip()

        async def notify(text: str) -> None:
            if chat_id and (getattr(config, "telegram_bot_token", "") or "").strip():
                from telegram_bridge import _send_rich
                await _send_rich(chat_id, text)

        async def on_done(text: str, res: Dict[str, Any]) -> None:
            done = TaskRequest(goal=f"（Claude Code 完成）{task}", session_id=req.session_id,
                               context={"triggered_by": "claude_code"})
            await self.tracker.create_task(done)
            await self.tracker.update_task_status(
                done.id, TaskStatus.COMPLETED if res.get("ok") else TaskStatus.FAILED, text)

        job = CC.start(task, where, notify, on_done)
        tail = "完成後會傳訊息給你。" if chat_id else "完成後可以問「Claude Code 做到哪了」。"
        return await self._finish_direct(
            req, f"🤖 已交給 Claude Code（工作 `{job}`）：「{task}」\n📁 {where}\n{tail}", True)

    async def _asked_again(self, req: TaskRequest, within_min: int = 10) -> bool:
        """The same question was answered in this session within the last
        `within_min` minutes (scheduled runs never count)."""
        if not req.session_id or (req.context or {}).get("triggered_by") == "schedule":
            return False
        try:
            from datetime import datetime as _dt, timedelta as _td
            from difflib import SequenceMatcher
            rows = await self.tracker.list_tasks(limit=4, session_id=req.session_id)
        except Exception:  # noqa: BLE001
            return False
        norm = lambda s: re.sub(r"[\s\W_]+", "", (s or "").lower())
        me = norm(req.goal)
        # A word or two is a reply, not a question asked again: "Yeah." twice
        # in voice mode went to the planner, which looked up the date
        # (demo2, 11/22); 「謝謝」 twice would too.
        if len(re.findall(r"[㐀-鿿぀-ヿ가-힯]|[^\W\d_]+|\d+", req.goal or "")) < 3:
            return False
        for r in rows:
            if r.get("id") == req.id or r.get("status") not in ("completed", "failed"):
                continue
            try:
                when = _dt.fromisoformat(str(r.get("created_at")))
            except ValueError:
                continue
            if _dt.utcnow() - when > _td(minutes=within_min):
                continue
            if SequenceMatcher(None, me, norm(r.get("goal"))).ratio() >= 0.85:
                logger.info("Task %s repeats an answered question — skipping shortcuts", req.id)
                return True
        return False

    async def _reminder(self, req: TaskRequest, new: Any, cancel_id: Optional[str]) -> TaskResult:
        """Create / list / cancel a one-shot reminder (reminders.py)."""
        import reminders as R
        from datetime import datetime
        try:
            if new is not None:
                if new.fire_at is None:
                    return await self._finish_direct(
                        req, f"⏰ 要什麼時候提醒你「{new.text}」？例如「明天早上 9 點提醒我{new.text}」"
                             "或「30 分鐘後提醒我」。", False)
                if new.fire_at <= datetime.now().astimezone():
                    return await self._finish_direct(
                        req, f"⏰ {R.when_label(new.fire_at)} 已經過了，要改成什麼時候？", False)
                row = await R.create(new, session_id=req.session_id or "",
                                     chat_id=str((req.context or {}).get("telegram_chat_id") or ""))
                return await self._finish_direct(req, R.describe_created(row), True)
            if cancel_id is not None:
                done, candidates = await R.cancel(cancel_id, req.session_id or "")
                if done:
                    return await self._finish_direct(
                        req, f"🗑 已取消：{R.when_label(done['fire_at_local'])} {done['text']}", True)
                if not candidates:
                    return await self._finish_direct(req, "⏰ 沒有找到這個提醒。\n" +
                                                     R.describe_pending(await R.pending(req.session_id or "")), False)
                return await self._finish_direct(
                    req, "⏰ 要取消哪一個？說「取消提醒 <編號>」：\n" + R.describe_pending(candidates), False)
            return await self._finish_direct(req, R.describe_pending(await R.pending(req.session_id or "")), True)
        except RuntimeError as exc:                     # reminders not started
            return await self._finish_direct(req, f"❌ 提醒功能沒有啟動：{exc}", False)

    async def _personal(self, req: TaskRequest, cal_q: Any, mail_q: bool,
                        person: Optional[str] = None) -> TaskResult:
        """今天有什麼行程 / 有什麼新信 — the asking person's own Google
        calendar and Gmail, read-only. Nobody's in the web UI or a group."""
        import google_auth as GA
        import google_personal as G
        # Not available here is an answer, not a failure: someone without
        # Google (or on the web UI) uses everything else as usual.
        import privacy as _pv
        if not _pv.has_account(person):
            return await self._finish_direct(req, G.ONLY_TELEGRAM, True)
        if not GA.configured():
            return await self._finish_direct(req, "📅 " + GA.NOT_CONFIGURED, True)
        acct = await GA.account(person)
        if not acct:
            return await self._finish_direct(req, GA.NOT_LINKED, True)
        try:
            if cal_q:
                first, days, label = cal_q
                evs = await G.events_for_days(first, days, person)
                return await self._finish_direct(req, G.describe_events(evs, label, multi_day=days > 1), True)
            return await self._finish_direct(req, G.describe_mail(await G.unread(person=person)), True)
        except G.PersonalError as exc:
            return await self._finish_direct(req, f"❌ {exc}", False)

    async def _google_link(self, req: TaskRequest, person: Optional[str],
                           cmd: Optional[str], callback: Any) -> TaskResult:
        """Link / unlink this person's Google account (google_auth.py) —
        never the web UI's person, which anyone reaching the server shares."""
        import google_auth as GA
        import google_personal as G
        import privacy as _pv
        if not _pv.has_account(person):
            return await self._finish_direct(req, G.ONLY_TELEGRAM, True)
        try:
            if callback:
                res = await GA.finish(person, *callback)
                miss = []
                if GA.CAL_SCOPE in res["missing"]:
                    miss.append("行事曆")
                if GA.MAIL_SCOPE in res["missing"]:
                    miss.append("Gmail")
                msg = f"✅ 已連結 Google：{res['email'] or '你的帳號'}（唯讀）"
                if miss:
                    msg += (f"\n⚠️ 你沒有允許讀取{'和'.join(miss)}，這部分用不了。"
                            "要補的話重新說「連結我的 Google」，兩項都勾選。")
                msg += "\n現在可以問「今天有什麼行程」「有什麼新信」「早安簡報」。解除請說「解除 Google」。"
                return await self._finish_direct(req, msg, True)
            if cmd == "unlink":
                email = await GA.unlink(person)
                return await self._finish_direct(
                    req, f"🗑 已解除 Google 連結（{email}），授權也已在 Google 撤銷。" if email
                    else "你沒有連結 Google。", True)
            if cmd == "status":
                acct = await GA.account(person)
                if not acct:
                    return await self._finish_direct(req, "你沒有連結 Google（不連結也可以照常使用其他功能）。", True)
                state = "正常" if acct["status"] == "ok" else "已失效，請重新說「連結我的 Google」"
                return await self._finish_direct(req, f"🔗 已連結 {acct['email']}（{state}）", True)
            url = GA.begin(person)
            return await self._finish_direct(req, (
                "🔗 連結你的 Google（唯讀：行事曆、Gmail）：\n"
                f"1. 打開這個連結並登入：{url}\n"
                "2. 出現「Google 尚未驗證這個應用程式」時，按「進階」→「前往」；同意畫面兩項都勾選。\n"
                "3. 最後會停在一個打不開的頁面（127.0.0.1）。**複製那一頁的網址，貼回這裡**就完成了。\n"
                "連結 15 分鐘內有效、只能用一次。若 Telegram 內建瀏覽器顯示「已封鎖」，請改用 Safari 或 Chrome 開啟。"
            ), True)
        except GA.GoogleAuthError as exc:
            return await self._finish_direct(req, f"❌ {exc}", False)
        except RuntimeError as exc:                     # google_auth not started
            return await self._finish_direct(req, f"❌ Google 連結功能沒有啟動：{exc}", False)

    async def _browser_link(self, req: TaskRequest, person: Optional[str], cmd: str) -> TaskResult:
        """Pair / unpair / check this person's browser (browser_bridge.py)."""
        import browser_bridge as BB
        if not person:
            return await self._finish_direct(req, BB.ONLY_TELEGRAM, True)
        try:
            if cmd == "unlink":
                n = await BB.unlink(person)
                return await self._finish_direct(
                    req, "🗑 已解除，OpenTeddy 不會再使用你的瀏覽器。" if n else "你沒有連接瀏覽器。", True)
            if cmd == "status":
                st = await BB.status(person)
                if not st["linked"]:
                    return await self._finish_direct(req, BB.not_linked_text(person), True)
                if not st["online"]:
                    return await self._finish_direct(req, "🔗 瀏覽器已配對，但現在沒有連上（Chrome 沒開或電腦關機）。", True)
                state = "（你按了暫停）" if st["paused"] else ""
                return await self._finish_direct(req, f"🟢 已連上：{'、'.join(st['online'])}{state}", True)
            code = BB.begin(person)
        except RuntimeError as exc:                     # browser_bridge not started
            return await self._finish_direct(req, f"❌ 瀏覽器連接功能沒有啟動：{exc}", False)
        addr = BB.server_address()
        return await self._finish_direct(req, (
            "🔗 連接你的瀏覽器\n"
            "1. 在電腦的 Chrome 裝 OpenTeddy 擴充功能（還沒裝的話：下載 "
            f"{addr or '<OpenTeddy 網址>'}/browser/extension.zip 並解壓縮，打開 chrome://extensions，"
            "開啟右上角「開發人員模式」，按「載入未封裝項目」選那個資料夾）。\n"
            "2. 按 Chrome 右上角的 OpenTeddy 圖示，填入：\n"
            f"   OpenTeddy 網址：{addr or '你平常打開 OpenTeddy 網頁的網址'}\n"
            f"   配對碼：{code}\n"
            f"配對碼 {BB.CODE_TTL_S // 60} 分鐘內有效、只能用一次。\n"
            "（這個 Chrome 已經從 OpenTeddy 網頁配對過的話：按圖示，展開「也讓 Telegram 或網頁使用」，"
            "只填配對碼就好，網頁那邊照樣能用。）\n\n"
            "連上之後可以說「看一下我 Chrome 開著的頁面」或「幫我在 momo 搜尋電風扇」。"
            "送出、購買、刪除之前我都會先問你；密碼和信用卡我不會幫你填。"
        ), True)

    async def _typhoon(self, req: TaskRequest, zh: bool) -> TaskResult:
        import typhoon
        try:
            return await self._finish_direct(req, await typhoon.report(zh), True)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Typhoon lookup failed: %s", exc)
            return await self._finish_direct(
                req, "❌ 颱風資料（日本氣象廳）暫時連不上，請稍後再試，或查中央氣象署。" if zh
                else "❌ The typhoon data (JMA) can't be reached right now.", False)

    async def _self_review(self, req: TaskRequest, days: int) -> TaskResult:
        import self_review
        try:
            rep = await self_review.build_report(self.tracker, days=days)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Self review failed")
            return await self._finish_direct(req, f"❌ 自我體檢失敗：{type(exc).__name__}: {exc}", False)
        return await self._finish_direct(req, rep["text"], True)

    async def _weather(self, req: TaskRequest, q: Any) -> Optional[TaskResult]:
        """The forecast, or None when the place can't be found: the place is
        read out of free text by a pattern, and on 11/19 "去 yahoo 幫我找出
        明天的天氣預測" came out as the place 「找出」 and the task failed.
        A guess that doesn't resolve shouldn't end the task, so the normal
        pipeline takes it (and can go to the site the person named)."""
        import weather
        try:
            # A voice conversation gets it said, not the card read out.
            spoken = bool((req.context or {}).get("voice"))
            return await self._finish_direct(
                req, await (weather.spoken_forecast(q) if spoken else weather.forecast(q)), True)
        except ValueError as exc:                       # unknown place
            logger.info("Weather shortcut steps aside (%s); the agent takes it", exc)
            return None
        except Exception as exc:  # noqa: BLE001 — network / API trouble
            logger.warning("Weather lookup failed: %s", exc)
            msg = ("❌ 天氣服務暫時連不上（Open-Meteo），請稍後再試。" if q.zh
                   else "❌ The weather service (Open-Meteo) can't be reached right now.")
            return await self._finish_direct(req, msg, False)

    async def _home_xiaoai(self, req: TaskRequest, mode: str, text: str) -> TaskResult:
        """叫小愛說… / 叫小愛打開冷氣 — straight to the speaker, no model,
        so a 07:40 weekday reminder doesn't depend on a planning round."""
        import home_assistant as HA
        try:
            await HA.xiaoai(text, execute=(mode == "command"))
        except HA.HAError as exc:
            return await self._finish_direct(req, f"❌ {exc}", False)
        msg = f"🔊 小愛說了：「{text}」" if mode == "say" else f"🔊 已請小愛執行：「{text}」"
        return await self._finish_direct(req, msg, True)

    async def _home_confirm(self, req: TaskRequest, code: str) -> TaskResult:
        import home_assistant as HA
        try:
            done = await HA.confirm(code)
        except HA.HAError as exc:
            return await self._finish_direct(req, f"❌ {exc}", False)
        return await self._finish_direct(
            req, f"🏠 已確認並執行：{done['entity_id']} → {done['service']}", True)

    async def _direct_print(self, req: TaskRequest, cmd: Any) -> TaskResult:
        """Print the attached files (or the session's latest upload) and
        report job ids plus printer warnings such as low toner."""
        import printing
        zh = printing.is_zh(cmd.text) or not cmd.text
        files = list(cmd.attachments)
        reused = False
        if not files and cmd.explicit:
            files = await self._recent_uploads(req)
            reused = bool(files)
        lines: List[str] = []
        ok = False
        if not files:
            lines.append("請先上傳要列印的檔案，再說「列印」。" if zh
                         else "Upload the file you want printed first, then say \"print\".")
        else:
            printer: Optional[str] = None
            try:
                printer = await asyncio.to_thread(printing.default_printer)
            except printing.PrintError as exc:
                lines.append(f"❌ {exc}")
            if printer:
                status_task = asyncio.create_task(asyncio.wait_for(
                    asyncio.to_thread(printing.printer_status, printer), 8))
                extra = cmd.options.describe(zh)
                for f in files:
                    name = os.path.basename(f)
                    try:
                        job = await asyncio.to_thread(printing.print_file, f, printer, cmd.options)
                        ok = True
                        num = job["job_id"].rsplit("-", 1)[-1] if job["job_id"] else ""
                        pages = f"{job['pages']} 頁" if (zh and job.get("pages")) else (
                            f"{job['pages']} pages" if job.get("pages") else "")
                        detail = "，".join(x for x in (pages, extra) if x) if zh else ", ".join(x for x in (pages, extra) if x)
                        if zh:
                            lines.append(f"🖨️ 已送出列印：{name}" + (f"（{detail}）" if detail else "")
                                         + (f"，工作編號 {num}" if num else ""))
                        else:
                            lines.append(f"🖨️ Sent to the printer: {name}" + (f" ({detail})" if detail else "")
                                         + (f", job {num}" if num else ""))
                    except printing.PrintError as exc:
                        lines.append(f"❌ {name}：{exc}" if zh else f"❌ {name}: {exc}")
                    except Exception as exc:  # noqa: BLE001
                        lines.append(f"❌ {name}：{type(exc).__name__}: {exc}")
                try:
                    st = await status_task
                    model = st.get("model") or printing.display_name(printer)
                    lines.insert(0, f"印表機：{model}" if zh else f"Printer: {model}")
                    for w in printing.status_warnings(st, zh=zh):
                        lines.append(f"⚠️ {w}")
                except Exception:  # noqa: BLE001
                    lines.insert(0, f"印表機：{printing.display_name(printer)}" if zh
                                 else f"Printer: {printing.display_name(printer)}")
                if reused:
                    lines.append("（這次沒有附檔，印的是這個對話最近上傳的檔案。）" if zh
                                 else "(No file attached, so I printed the latest upload in this chat.)")
        summary = "\n".join(lines)
        status = TaskStatus.COMPLETED if (ok or not files) else TaskStatus.FAILED
        st_rec = SubTask(parent_task_id=req.id, description=req.goal, agent=AgentRole.EXECUTOR,
                         order=0, status=status, result=summary, confidence=1.0 if ok else 0.0)
        try:
            await self.tracker.create_subtask(st_rec)
            await self.tracker.update_subtask(st_rec)
            await self.tracker.update_task_status(req.id, status, summary)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Direct print tracker write failed: %s", exc)
        logger.info("Direct print for task %s: %s", req.id, summary.replace("\n", " | "))
        return TaskResult(task_id=req.id, status=status, summary=summary, subtasks=[st_rec],
                          skills_used=[], new_skills_created=[])

    async def _recent_turns_block(self, req: TaskRequest, max_turns: int = 4,
                                  max_chars: int = 2400) -> str:
        """The last few exchanges of THIS session, oldest first.

        Long-term memory is semantic retrieval over past task summaries —
        good for "what did we learn", useless for "what did I just say".
        Each Telegram message is its own task, so without this the model
        answering "我剛剛有提供附件給您了" had never seen the previous
        turn. Goes into the user prompt, never the system prompt, so the
        system prefix stays cacheable. Skipped for scheduled runs: a daily
        report must not be steered by yesterday's report.
        """
        history = (req.context or {}).get("history")
        if isinstance(history, list) and history:
            return self._history_block(history, max_chars)
        if not req.session_id or (req.context or {}).get("triggered_by") == "schedule":
            return ""
        try:
            rows = await self.tracker.list_tasks(limit=max_turns + 2, session_id=req.session_id)
        except Exception:  # noqa: BLE001
            return ""
        turns = [r for r in rows if r.get("id") != req.id
                 and r.get("status") in ("completed", "failed", "escalated")][:max_turns]
        if not turns:
            return ""
        blocks: List[str] = []
        from datetime import datetime as _dt
        now = _dt.utcnow()
        for r in reversed(turns):                 # oldest first
            from print_intent import split_manifest
            paths, goal = split_manifest(r.get("goal") or "")
            if paths:                               # keep the paths: "that file" must stay findable
                goal = f"[附件: {', '.join(paths)}] " + goal
            summ = re.sub(r"\s+", " ", (r.get("summary") or "").strip())
            # An older turn says how old it is, so the model can tell
            # yesterday's talk from this one: a voice session opened in the
            # morning read the previous afternoon's 「今天幾月幾號？」 as the
            # question (demo2, 11/22).
            age = ""
            try:
                hours = (now - _dt.fromisoformat(str(r.get("created_at")))).total_seconds() / 3600
                if hours >= 1:
                    age = f"（{int(hours)} 小時前）" if hours < 48 else f"（{int(hours // 24)} 天前）"
            except (TypeError, ValueError):
                pass
            blocks.append(f"{age}使用者：{goal[:300]}\n助理：{summ[:500]}")
        text = "\n\n".join(blocks)
        if len(text) > max_chars:
            text = "…" + text[-max_chars:]
        return "【最近的對話（同一個對話串，舊→新；回答時可引用）】\n" + text

    @staticmethod
    def _history_block(history: List[Any], max_chars: int) -> str:
        """The earlier messages an app sent along (OpenAI style, POST
        /v1/chat/completions) when it doesn't use an OpenTeddy session: the
        same block _recent_turns_block makes from this session's tasks."""
        label = {"user": "使用者", "assistant": "助理", "system": "（App 的說明）"}
        lines: List[str] = []
        for m in history:
            if not isinstance(m, dict) or m.get("role") not in label:
                continue
            content = re.sub(r"\s+", " ", str(m.get("content") or "")).strip()
            if content:
                sep = "" if m["role"] == "system" else "："
                lines.append(f"{label[m['role']]}{sep}{content[:600]}")
        if not lines:
            return ""
        text = "\n".join(lines)
        if len(text) > max_chars:
            text = "…" + text[-max_chars:]
        return "【最近的對話（同一個對話串，舊→新；回答時可引用）】\n" + text

    _MUST_CHANGE_SYSTEM = (
        "You check one step of an AI agent's plan. Reply with JSON only: "
        '{"must_change_files": true} if the step, to be done, has to create, edit or save a file: '
        "build or write an app, web app, web page, site, game, script or program; fix a file; "
        "save a report, chart or data file; "
        '{"must_change_files": false} if looking, reading, checking, analysing, searching, '
        "running something or answering is enough — including an answer given in the reply "
        "as a list, table, JSON or code block."
    )

    async def _step_must_change_files(self, st: SubTask) -> bool:
        """The fast model's judgment; False when it can't say."""
        try:
            import fast_model
            reply = await fast_model.ask(self, self._MUST_CHANGE_SYSTEM, (st.description or "")[:1500],
                                         max_tokens=30, label="[step-check]", json_mode=True,
                                         task_id=st.parent_task_id)
            return bool(json.loads(reply).get("must_change_files"))
        except Exception as exc:  # noqa: BLE001
            logger.debug("step-check skipped: %s", exc)
            return False

    async def _pick_skills(self, req: TaskRequest) -> None:
        """Put the picked skills' guides in req.context ('skill_guides'),
        where _plan and every executor step read them. A failed pick
        only means planning without skills."""
        if req.context is None:
            req.context = {}
        if "skill_guides" in req.context:
            return
        try:
            import agent_skills
            names = await agent_skills.pick(self, req.goal, task_id=req.id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Skill pick failed for task %s (no skills): %s", req.id, exc)
            return
        req.context["skill_guides"] = agent_skills.guide_text(names) if names else ""
        if names:
            req.context["skills"] = names
            logger.info("Skills for task %s: %s", req.id, ", ".join(names))
            await self._emit_task_event("task.skills", req, skills=names)

    async def _emit_task_event(self, kind: str, req: TaskRequest, **extra: Any) -> None:
        """Broadcast a task-level event (task.started / task.done) on the
        same channel as tool events. Best-effort: a UI hiccup must never
        fail the task."""
        push = getattr(self.executor, "_push_event", None)
        if not push:
            return
        try:
            await push({"type": kind, "task_id": req.id,
                        "session_id": req.session_id, **extra})
        except Exception as exc:  # noqa: BLE001
            logger.debug("task event %s failed: %s", kind, exc)

    async def _plan(self, req: TaskRequest) -> List[SubTask]:
        """Ask Gemma to decompose the goal into SubTasks.
        Injects relevant memory context into the system prompt when available."""
        # A chore in the person's own browser is ONE subtask in their own
        # words. Split up, what was read on one page and the element numbers
        # don't reach the next step, and the planner rewrites the request:
        # the 2026-11-04 web eval lost page 2 of an order history, turned
        # "buy" into "add to cart", and asked for an address the open tab
        # already had.
        try:
            import browser_bridge as _bb
            import privacy as _pv
            if _bb.looks_like_browser_chore(req.goal) and await _bb.linked(_pv.current_person()):
                logger.info("Browser chore: one subtask, no planner, for task %s", req.id)
                return [SubTask(parent_task_id=req.id, description=_bb.chore_description(req.goal),
                                agent=AgentRole.EXECUTOR, order=0)]
        except Exception as exc:  # noqa: BLE001
            logger.debug("browser chore check skipped: %s", exc)

        active_skills = await self.skill_factory.list_active_skills()
        # Skills named like a tool are hidden: the planner would pick them
        # as a "skill" when it meant the tool (see Executor._try_skill).
        from tool_registry import tool_registry as _tools
        skill_names   = [s.name for s in active_skills if s.name not in getattr(_tools, "_tools", {})]

        # ── Retrieve long-term memory context ────────────────────────────────
        # Scoped to the request's session_id so cross-project memories don't
        # leak in (e.g. prior mold-harvester tasks bleeding into a fresh
        # Pixelle-Video deployment).
        memory_ctx = ""
        if self.memory is not None:
            try:
                memory_ctx = await self.memory.get_context_for_task(
                    req.goal, session_id=req.session_id,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Memory retrieval failed (non-fatal): %s", exc)

        # Pick the plan prompt based on the session's mode. This is the key
        # insight behind the mode selector: instead of one prompt trying to
        # classify the task, we hand Gemma a prompt already specialised for
        # the user's declared intent.
        mode_value = req.mode.value if hasattr(req.mode, "value") else str(req.mode)
        base_prompt = _plan_prompt_for_mode(mode_value, config.gemma_model)

        # User-defined agent persona (session created from an agent
        # template) — standing instructions shape HOW this agent plans:
        # a "財務 DB 分析師" should plan DB queries + reports, not
        # generic shell exploration.
        _persona = (req.context or {}).get("agent_persona") or ""
        if _persona:
            base_prompt += (
                "\n\n--- Agent persona (standing instructions for this "
                "session's role — plan accordingly) ---\n" + _persona
            )

        # Skills picked for this request (_pick_skills): plan by them,
        # including the checks they ask for.
        _guides = (req.context or {}).get("skill_guides") or ""
        if _guides:
            base_prompt += (
                "\n\n--- 這個請求要照下面的做法手冊（skill）規劃，"
                "手冊要求的驗證步驟也要排進子任務 ---\n" + _guides
            )

        # Outbound API access for action-taking agents. Names + hosts
        # only; the secrets stay server-side (see tools/http_tool.py).
        _api = (req.context or {}).get("api_access") or {}
        if _api.get("credentials") or _api.get("domains") or _api.get("docs"):
            base_prompt += (
                "\n\n--- 本 agent 可呼叫外部 API ---\n"
                f"允許的網域：{', '.join(_api.get('domains') or []) or '(未設定)'}\n"
                f"可用憑證名稱：{', '.join(_api.get('credentials') or []) or '(無)'}\n"
                "用 `http_get` / `http_post` 呼叫;需要帶憑證時，在 header 或 "
                "body 寫 `{{CRED:名稱}}` 佔位符（例如 "
                'Authorization: "Bearer {{CRED:api_token}}"），系統會在送出'
                "前替換成真正的值。**你看不到也不需要知道憑證內容**，不要"
                "猜測或編造。只有允許網域的請求會帶上憑證。"
            )
            if _api.get("docs"):
                base_prompt += (
                    "\n\n可用的 API 端點（依此規劃，不要臆造端點或參數）：\n"
                    + _api["docs"]
                )

        # Connected database — only present when the session actually has
        # one, so the static mode prompts stay untouched for everyone else.
        _dbctx = (req.context or {}).get("db_context") or ""
        if _dbctx:
            _dbschema = (req.context or {}).get("db_schema") or ""
            if _dbschema:
                # Schema already known — go STRAIGHT to db_query. This is
                # the difference between 1 planned step and ~9 exploration
                # rounds of describe-table (measured: ~5 min on a 35B).
                #
                # Guidance length is TIER-AWARE. OpenTeddy's default is a
                # local model, and long multi-clause strategy text degrades
                # small models — they follow the last thing they read. Big
                # / cloud models get the full budget strategy; smaller ones
                # get the short imperative version. Correctness rules that
                # matter for every tier (entity-table matching, no web
                # search) are in the shared part.
                from model_profile import model_tier as _mt
                from config import is_cloud_mode as _icm
                # Cloud mode plans with a commercial model — always the
                # strongest tier, regardless of what the local model tag
                # says (a cloud model id carries no size to parse).
                _tier = "open" if _icm() else _mt(config.gemma_model)
                _strategy = (
                    "**查詢預算策略**（工具呼叫上限 ~10 次，是稀缺資源）：先從"
                    "上面的 schema 想好完整 JOIN 路徑，目標 **2-3 條查詢內"
                    "拿到最終答案**：1 條鎖定過濾鍵（如品牌/組織 id）→ 1 條 "
                    "JOIN 直接取最終結果。❌ 不要逐層探索關聯、不要逐頁翻"
                    "被截斷的清單（改用 COUNT / 聚合 / WHERE 縮小）。"
                    "**最終 JOIN 要早下，不要留到預算用完才想執行。**\n"
                ) if _tier == "open" else (
                    "查詢要精簡：先用 1 條查詢鎖定過濾鍵，再用 1 條 JOIN "
                    "取最終結果。不要逐層慢慢試。\n"
                )
                base_prompt += (
                    "\n\n--- ⚠️ 本 session 已連接資料庫（" + _dbctx + "）---\n"
                    "已知資料表結構（先前快照，欄位為 name(type)）：\n"
                    + _dbschema +
                    "\n\n資料 / 統計 / 查詢類問題：直接從上面挑相關的表，用 "
                    "`db_query` 下 SELECT 回答（唯讀）。**不需要**再跑 "
                    "db_list_tables / db_describe_table 逐張探索。\n"
                    "**挑表原則 — 問什麼實體就查什麼實體的表**：問「工廠」就"
                    "查工廠主表、問「倉庫」就查倉庫主表、問「品牌下的 X」就先"
                    "用品牌表/組織表找出關聯再帶出 X。❌ 絕對不要用帳號、"
                    "使用者、log 這類旁支表去回答實體問題（例如用 "
                    "account.company_name 猜品牌 → 會答出一堆帳號而不是工廠）。"
                    "找不到對應實體表時，寧可先 db_describe_table 確認，"
                    "也不要用不相干的表硬湊答案。\n"
                    "**查詢與報告同一步完成**：查詢完直接在同一個子任務把答案"
                    "寫成**給人看的 markdown 報告**（標題 + 表格 + 重點摘要，"
                    "需要圖表時照本模式的 ```chart 慣例）。"
                    "❌ 最終答案不可以是原始 JSON／欄位傾印 — 那是內部格式，"
                    "使用者要看的是整理過的報告。"
                    "❌ 不要另外規劃「整理結果 / 輸出報告」的獨立子任務 — "
                    "那會多一整輪執行且沒有新資訊。簡單問題 1 個子任務就夠。\n"
                    + _strategy +
                    "❌ 不要用 web_search / browser_fetch 去找內部營運資料"
                    "（品牌、工廠、倉庫、訂單、庫存等都在資料庫裡）。"
                )
            else:
                base_prompt += (
                    "\n\n--- ⚠️ 本 session 已連接資料庫（" + _dbctx + "）---\n"
                    "資料 / 統計 / 查詢類問題一律**優先查這個資料庫**，標準流程：\n"
                    "  1) `db_list_tables` 列出所有資料表\n"
                    "  2) `db_describe_table` **只看名稱與問題相關的表**"
                    "（sensor/log/messaging 這類明顯無關的不要看）\n"
                    "  3) `db_query` 下 SELECT 取數據回答（唯讀）\n"
                    "**查詢與報告同一步完成**：最後的查詢子任務直接在 result "
                    "輸出完整 markdown 報告，❌ 不要另外規劃「整理結果 / 輸出"
                    "報告」的獨立子任務。\n"
                    "❌ 不要用 web_search / browser_fetch 去找內部營運資料"
                    "（品牌、工廠、倉庫、訂單、庫存等都在資料庫裡，不在網路上）。\n"
                    "只有確認資料庫沒有該資料時，才考慮外部搜尋。"
                )

        # For Code / Analytic modes, tell Gemma what the agent workspace is
        # so the shell plan uses a known directory (git clones land there
        # by default, not scattered across /tmp or the server's cwd). Chat
        # mode doesn't touch the filesystem so we skip this.
        workspace_hint = ""
        if mode_value in ("code", "analytic"):
            try:
                # Use effective workspace so Gemma sees THIS session's path
                # (the user may have pointed this session at a specific
                # project folder; telling Gemma "clone into agent-workspace"
                # would be wrong in that case).
                from config import effective_workspace_dir
                ws = os.path.abspath(effective_workspace_dir())
                ws_basename = os.path.basename(ws.rstrip("/"))
                workspace_hint = (
                    f"\n\n【工作目錄 — 非常重要，常踩坑，一定要讀完】\n"
                    f"  Workspace 絕對路徑：{ws}\n"
                    f"  所有 shell 指令的 cwd 預設就是這個路徑（不用 cd 進去）。\n"
                    f"  此路徑以外的一切**不存在於你的世界**，別去 reach 出去。\n"
                    f"\n"
                    f"  【規則 1 — 有 git URL 就一定要 clone，不准跳過】\n"
                    f"  若任務裡有 github.com / gitlab.com 之類的 URL，**第一個子任務**\n"
                    f"  **必須**是 `git clone <URL>`，不管記憶裡說什麼。記憶可能壞、\n"
                    f"  可能舊、可能路徑根本不對。**先 clone 再說**。\n"
                    f"    ✅ [{{description: 'git clone https://github.com/x/y'}}, {{...}}]\n"
                    f"    ❌ 第一步直接 docker_project_detect（repo 可能不存在）\n"
                    f"\n"
                    f"  【規則 2 — 禁止 `..` 路徑】\n"
                    f"  絕對不要用 `../X` / `./../X` 這種會跳出 workspace 的路徑。\n"
                    f"  所有 clone 下來的專案都在 workspace 底下，直接用 `<repo>/` 就好。\n"
                    f"    ❌ `docker_project_detect(working_dir='../Pixelle-Video')`\n"
                    f"    ❌ `cd ../Pixelle-Video && ...`\n"
                    f"    ✅ `docker_project_detect(working_dir='Pixelle-Video')`\n"
                    f"    ✅ `cd Pixelle-Video && ...`\n"
                    f"\n"
                    f"  【規則 3 — 禁止 workspace 前綴】\n"
                    f"  也不要在 shell 指令寫 `{ws_basename}/` 前綴 —— shell 已經\n"
                    f"  在 `{ws_basename}` 裡面，再 cd 會找 `{ws_basename}/{ws_basename}/`\n"
                    f"  這個不存在的雙層路徑，cd 失敗，`&&` 後面全部靜默跳過。\n"
                    f"    ❌ `cd ./{ws_basename}/y && ...`\n"
                    f"    ❌ `cd {ws_basename}/y && ...`\n"
                    f"    ✅ `cd y && ...`\n"
                    f"\n"
                    f"  【規則 4 — 驗證要真的看到服務】\n"
                    f"  `docker compose up` 之後必須 `docker compose ps` 確認。\n"
                    f"  若只有表頭 `NAME STATUS SERVICE` 沒有服務 row，**那是失敗**\n"
                    f"  （通常 cwd 錯了或 compose 檔根本沒載入），不是成功。\n"
                    f"  下一步用 docker_diagnose 或 compose_validate 找根因。\n"
                    f"\n"
                    f"  【規則 5 — 看到 `no such file` / `cannot list` 立刻查上游】\n"
                    f"  這代表某個前置步驟沒做或做錯了。不要無視繼續往下跑。\n"
                    f"\n"
                    f"  【規則 6 — 絕對禁止對 OpenTeddy 本體動手術】\n"
                    f"  OpenTeddy 自己的原始碼目錄**不是**你的工作目錄。\n"
                    f"  不要把 working_dir 設成 OpenTeddy 的專案根目錄，\n"
                    f"  也不要 cd 進去跑 docker compose / rm / mv 等會改\n"
                    f"  變狀態的指令 —— 會搞壞正在跑的 agent。只有 `{ws_basename}/`\n"
                    f"  底下的子目錄才是合法沙盒。shell_tool 會硬性擋下違反\n"
                    f"  這條規則的指令，計劃階段就要避開。\n"
                    f"\n"
                    f"  【規則 7 — 相信 session workspace，不要自作主張傳絕對路徑】\n"
                    f"  你看到的 workspace 路徑（{ws}）是這個 session 專屬的。\n"
                    f"  下面那些 tool / shell 指令，working_dir 一律用**相對路徑**\n"
                    f"  （就寫子目錄名，例如 `worldmonitor`、或留空 = 直接在 workspace）。\n"
                    f"  **禁止**在 tool call 裡把 working_dir 填絕對路徑跳出這個範圍\n"
                    f"  （例如 /home/user/OpenTeddy、/home/user/otherproject）—— 那是\n"
                    f"  繞過 session 設定，使用者會很困擾。\n"
                )
            except Exception:  # noqa: BLE001
                pass

        system_prompt = base_prompt + workspace_hint

        recent = await self._recent_turns_block(req)
        if (req.context or {}).get("asked_again"):
            recent += ("\n\n（注意：使用者剛剛問過幾乎一樣的問題，上一個回答沒有幫到他。"
                       "請換個方法或工具回答，不要重複上一個回答。）")
        # What changes per task (time, memory, recent turns) goes here, not
        # in the system prompt, so the system prefix is reused across plans.
        import knowledge as _kb
        prompt = (
            _clock_note()
            + (memory_ctx + "\n\n" if memory_ctx else "")
            + await _kb.block_for(req.goal, spoken=bool((req.context or {}).get("voice")))
            + (recent + "\n\n" if recent else "")
            + f"Goal: {req.goal}\n\n"
            f"Available skills: {json.dumps(skill_names)}\n\n"
            "Output the sub-task plan now."
        )
        # Routes to cloud LLM when llm_mode='cloud' so the user with
        # no Ollama installed can still get a plan. Otherwise stays on
        # Gemma. See _orchestrator_complete for fallback behaviour.
        raw_plan = await self._orchestrator_complete(
            prompt, system_prompt,
            task_id=req.id,
            task_description=f"[plan] {req.goal[:100]}",
        )
        subtasks  = self._parse_plan(raw_plan, req.id, req.goal)

        if not subtasks:
            # Fallback: single subtask = the whole goal
            subtasks = [
                SubTask(
                    parent_task_id=req.id,
                    description=req.goal,
                    agent=AgentRole.EXECUTOR,
                    order=0,
                )
            ]
        subtasks = self._pin_named_paths(subtasks, req.goal)
        logger.info("Planned %d subtasks for task %s", len(subtasks), req.id)
        return subtasks

    @staticmethod
    def _pin_named_paths(subtasks: List[SubTask], goal: str) -> List[SubTask]:
        """Keep the person's file paths in the steps, ~ expanded.

        The planner rewrites the request into steps and small models drop
        or misread the folder. On 2026-12-17 "Analyze
        ~/OpenTeddy/examples/sales_sample.csv" became "read
        sales_sample.csv", and when the step did keep "~/OpenTeddy/…",
        qwen3.5:2b read ~ as the session workspace. So a ~ path in a step
        is written out in full, and a step that names only the file gets
        the path the person gave (./ and ../ stay as written: they mean
        the task's workspace, not the server's own folder).
        """
        if not subtasks or not goal:
            return subtasks
        named: Dict[str, str] = {}
        for raw in _NAMED_PATH_RE.findall(goal):
            full = os.path.expanduser(raw)
            base = os.path.basename(full)
            if base and base not in named:
                named[base] = full
        for st in subtasks:
            text = expand_home_paths(st.description or "")
            for base, full in named.items():
                # Only a bare mention: not already preceded by a folder.
                pat = re.compile(r"(?<![\w/.~-])" + re.escape(base) + r"(?![\w-])")
                if pat.search(text):
                    text = pat.sub(full.replace("\\", "\\\\"), text)
            st.description = text
        return subtasks

    @staticmethod
    def _flatten_cd_subtasks(subtasks: List[SubTask]) -> List[SubTask]:
        """Merge ``cd <path>`` subtasks into the following subtask.

        Each shell command runs in its own subprocess, so a bare ``cd``
        subtask has no lasting effect on subsequent subtasks. When the
        planner (Gemma) splits a directory switch and its operation into
        two separate subtasks — a classic mistake — collapse them into a
        single ``cd <path> && <next-command>`` subtask.

        A trailing bare cd with nothing after it is dropped (no-op).
        """
        if not subtasks:
            return subtasks

        flattened: List[SubTask] = []
        i = 0
        n = len(subtasks)
        while i < n:
            st = subtasks[i]
            match = _BARE_CD_RE.match(st.description or "")
            if match and i + 1 < n:
                path = match.group("path")
                nxt = subtasks[i + 1]
                next_desc = _LEADING_VERB_RE.sub("", nxt.description or "").strip()
                nxt.description = f"執行 cd {path} && {next_desc}"
                logger.info(
                    "Flattening bare 'cd %s' subtask into next: %r",
                    path, nxt.description[:120],
                )
                i += 1  # skip the bare cd; next iteration handles the merged next
                continue
            if match and i + 1 == n:
                logger.info(
                    "Dropping trailing bare 'cd %s' subtask (no-op).",
                    match.group("path"),
                )
                i += 1
                continue
            flattened.append(st)
            i += 1

        for idx, st in enumerate(flattened):
            st.order = idx
        return flattened

    async def _run_subtask(
        self, st: SubTask, context: Dict[str, Any], mode: str = "code",
    ) -> SubTask:
        """Execute one subtask with retry; only escalate to Claude after all retries fail.

        Each attempt is wrapped with ``asyncio.wait_for(timeout=subtask_timeout)``
        so that a hung local model (Qwen tool-call freeze) is detected and
        immediately escalated to Claude instead of blocking forever.

        On success, appends a verification result if a matching check exists.
        """
        # ── Cloud mode short-circuit ─────────────────────────────────────────
        # When Settings → LLM Mode is set to 'cloud', skip Qwen entirely
        # and hand the subtask straight to escalation.resolve() (= cloud
        # LLM via the configured provider). Saves the 5-10s Qwen first-
        # attempt latency on every subtask and prevents the "Qwen wrote
        # a confident-looking wrong answer" failure mode for users who
        # explicitly want max quality.
        #
        # Session-level local_only still wins via is_cloud_mode() — a
        # privacy-mode session inside a cloud-mode app stays local.
        # Planning (Gemma) currently still runs locally; full-cloud
        # planning is on the roadmap. The user gets a single round-trip
        # to the cloud per subtask which is the dominant cost saver.
        try:
            from config import is_cloud_mode as _is_cloud_mode
            cloud_routing = _is_cloud_mode()
        except Exception:  # noqa: BLE001
            cloud_routing = False

        if cloud_routing:
            logger.info(
                "Subtask %s — cloud mode active, bypassing Qwen and routing "
                "directly to escalation.resolve()",
                st.id,
            )
            try:
                return await _cloud_step(self, st, context, mode)
            except Exception as exc:  # noqa: BLE001
                # Cloud failed → fall through to local executor as a
                # safety net rather than failing the whole subtask. The
                # user picked cloud-first, not cloud-only; falling back
                # to local is a better UX than a hard error.
                logger.warning(
                    "Cloud-mode escalation failed for %s (%s) — falling "
                    "back to local executor", st.id, exc,
                )

        max_local_retries = getattr(config, 'escalation_failure_limit', 3)
        subtask_timeout   = getattr(config, 'subtask_timeout', 120)
        escalation_threshold = getattr(config, 'escalation_confidence_threshold', 0.6)

        # Subtasks that contain a long-running docker build get a much
        # bigger ceiling (1 hour) so the orchestrator doesn't cancel them
        # while shell_tool's silence-timeout is still happily watching
        # the build produce progress. Without this, `docker compose up
        # -d --build` on a fresh repo routinely tripped the 900s
        # subtask wrapper even though the build itself was healthy.
        desc_lower = (st.description or "").lower()
        effective_sub_timeout = subtask_timeout
        if any(kw in desc_lower for kw in
               ("docker compose up", "docker compose build", "docker-compose up",
                "docker build")):
            effective_sub_timeout = max(subtask_timeout, 3600)  # at least 1 hour
            logger.info(
                "Subtask %s looks docker-heavy — bumping wall timeout %ds → %ds "
                "(silence-timeout still watches for real hangs)",
                st.id, subtask_timeout, effective_sub_timeout,
            )

        prev_judged_hash: Optional[str] = None
        import workspace_changes
        _ws_before = workspace_changes.snapshot()
        for attempt in range(max_local_retries):
            try:
                # Deadline that CREDITS BACK time the subtask spent
                # blocked on a human approval prompt. A plain
                # asyncio.wait_for counted the user's deliberation
                # against the agent's execution budget, so approving a
                # long operation (video generation, a big build) after
                # thinking about it for a minute could cancel work that
                # was running perfectly — reported as "subtask timeout".
                # We poll a shielded task and push the deadline out by
                # whatever the approval gate banked.
                import time as _t
                from tools._context import human_wait_so_far, new_approval_budget
                _budget = new_approval_budget()
                # A retry carries what went wrong, so it isn't the same prompt again.
                _attempt_ctx = context
                if attempt:
                    _prev = (st.error or "").strip() or (
                        f"low confidence ({float(getattr(st, 'confidence', 0) or 0):.2f}); "
                        f"answer was: {(st.result or '')[:300]}")
                    _attempt_ctx = {**(context or {}), "previous_attempt_failed": _prev}
                _exec_task = asyncio.create_task(
                    self.executor.execute(st, _attempt_ctx, mode=mode)
                )
                _deadline = _t.monotonic() + float(effective_sub_timeout)
                while True:
                    # The clock stands still while a person is being asked
                    # (an approval card, a browser confirm) — however long
                    # they take.
                    _remaining = (
                        _deadline + float(_budget.get("paused", 0.0))
                        + human_wait_so_far(_budget)
                        - _t.monotonic()
                    )
                    if _remaining <= 0:
                        _exec_task.cancel()
                        try:
                            await _exec_task
                        except (asyncio.CancelledError, Exception):  # noqa: BLE001
                            pass
                        raise asyncio.TimeoutError
                    try:
                        # shield so the short poll interval can't cancel
                        # the real work; re-check the credit every 5s.
                        st = await asyncio.wait_for(
                            asyncio.shield(_exec_task),
                            timeout=min(_remaining, 5.0),
                        )
                        break
                    except asyncio.TimeoutError:
                        continue
            except asyncio.TimeoutError:
                logger.warning(
                    "Subtask %s timed out after %ds on attempt %d/%d — escalating to Claude.",
                    st.id, effective_sub_timeout, attempt + 1, max_local_retries,
                )
                st.status = TaskStatus.FAILED
                st.error  = (
                    f"地端模型執行超時（>{effective_sub_timeout}s）"
                    + (" — 本地端模式，不升級 Claude" if _is_local_only() else "，自動升級到 Claude")
                )
                await self.tracker.update_subtask(st)
                if _is_local_only():
                    return st  # respect privacy guardrail
                return await _cloud_step(self, st, context, mode, _ws_before)

            confidence = getattr(st, 'confidence', 1.0)

            if st.status != TaskStatus.FAILED and confidence >= escalation_threshold:
                # 地端成功 → 嘗試執行驗證指令
                verification = await self._verify_subtask(st)
                if verification:
                    text, is_healthy = verification
                    st.result = (st.result or "") + f"\n\n[驗證結果]\n{text}"
                    if not is_healthy:
                        logger.info(
                            "Subtask %s verification detected unhealthy state "
                            "— escalating to Claude.",
                            st.id,
                        )
                        st.status = TaskStatus.FAILED
                        st.error = (
                            "驗證發現容器不健康 / 未正常啟動"
                            + ("（本地端模式，不升級 Claude）" if _is_local_only()
                               else "，自動升級 Claude 診斷")
                        )
                        await self.tracker.update_subtask(st)
                        if _is_local_only():
                            return st
                        return await _cloud_step(self, st, context, mode, _ws_before)

                # ── Per-step deliverable verification (#2) ───────────
                # Pull the artifacts the executor produced for this
                # subtask, ask Qwen if any of them actually fulfils the
                # goal (vs. being a description / report / plan ABOUT
                # the goal — the snake.html "fake completion" pattern).
                # Last shot at retry — bumps the failure counter and
                # falls through to the loop's retry path.
                artifacts = self.executor.pop_subtask_artifacts(st.id)

                # ── #A: empty-artifact hallucination guard ───────────
                # Catches "claimed success without writing anything" —
                # the deliverable judge below needs a file to look at.
                # Whether this step had to change a file is the model's
                # call: a keyword list read "以程式碼輸出為 JSON 或
                # Markdown 表格" (answer in the reply) as "write a file"
                # and failed a correct price list (2026-11-11), and missed
                # "修好 X". Files changed by any means count, not just
                # artifacts.
                _changed = workspace_changes.changed_since(_ws_before)
                if (mode in ("code", "analytic") and not artifacts and _changed == []
                        and await self._step_must_change_files(st)):
                    logger.info("Subtask %s had to change a file but changed none — retrying.", st.id)
                    st.status = TaskStatus.FAILED
                    st.error = (
                        "這一步要改檔或產出檔案，但工作目錄裡沒有任何檔案被改動或新增 —— "
                        "找到原因、說明要怎麼改都不算完成。用 edit_file（改既有檔，old_text 從 "
                        "read_file 原樣複製）或 write_file（新檔）實際寫入，再確認結果。"
                    )
                    st.confidence = 0.3
                    await self.tracker.update_subtask(st)
                    continue

                deliverable = await self._verify_deliverable(st, artifacts)
                if deliverable:
                    judge_text, judge_ok, judged_path = deliverable
                    st.result = (st.result or "") + f"\n\n{judge_text}"
                    if not judge_ok:
                        cur_hash = self._file_hash(judged_path)
                        if cur_hash and cur_hash == prev_judged_hash:
                            # The retry produced a byte-identical file: the
                            # model has nothing different to give and the
                            # judge is disputing the same artifact it already
                            # saw. Another round only burns minutes (one run
                            # spent 10 min on three copies of the same
                            # query + report). Accept, with the judge's note
                            # attached so the reader can weigh it.
                            logger.warning(
                                "Subtask %s: judge FAILED an artifact identical to "
                                "the previous attempt — accepting with warning "
                                "instead of retrying.", st.id,
                            )
                            st.result += (
                                "\n\n[deliverable-judge] retry produced an identical "
                                "artifact — accepted with the judge's warning attached"
                            )
                            st.status = TaskStatus.COMPLETED
                            st.error = None
                            st.confidence = max(float(st.confidence or 0.0), 0.6)
                            await self.tracker.update_subtask(st)
                            return st
                        prev_judged_hash = cur_hash
                        logger.info(
                            "Subtask %s deliverable judge FAILED — "
                            "retrying with feedback.", st.id,
                        )
                        st.status = TaskStatus.FAILED
                        st.error = (
                            "Deliverable did not match the goal — looks like "
                            "a description / placeholder rather than the "
                            "requested artifact. " + judge_text
                        )
                        st.confidence = 0.3   # force the loop to retry
                        await self.tracker.update_subtask(st)
                        # Fall through to retry — DON'T return success.
                        continue

                await self.tracker.update_subtask(st)
                return st

            if getattr(self, "_ollama_busy", False):
                # Ollama's queue is full. Each retry would add another
                # request that never drains; stop here and let the
                # failure surface with the operator message.
                logger.warning("Subtask %s: Ollama queue full — not retrying.", st.id)
                break
            # The loop detector or the round limit ended this attempt: the
            # model went round in circles. Two more local runs of the same
            # step did exactly the same (a lamp command: 3 × 10 rounds, ten
            # minutes of GPU). Hand it on instead.
            _why = getattr(self.executor, "pop_exit_reason", lambda _sid: None)(st.id)
            if _why in ("loop", "max_rounds"):
                logger.warning(
                    "Subtask %s attempt %d ended by the %s guard — not retrying it locally.",
                    st.id, attempt + 1, _why,
                )
                break
            logger.info(
                "Subtask %s local attempt %d/%d failed (conf=%.2f), retrying...",
                st.id, attempt + 1, max_local_retries, confidence,
            )

        # A chore in the person's browser can't be finished by a cloud model —
        # it has no browser — and on 2026-11-05 one escalated anyway and made
        # up a story about "the previous failure". It fails honestly instead.
        if "browser_" in (st.description or "") and not _is_local_only():
            logger.info("Subtask %s is a browser chore — not escalating to a cloud model.", st.id)
            st.status = TaskStatus.FAILED
            st.error = ((st.error or "") + "\n\n瀏覽器的工作不交給雲端模型：它沒辦法操作你的瀏覽器。").strip()
            await self.tracker.update_subtask(st)
            return st
        # 所有重試都失敗 → 才升級到 Claude（本地端模式除外）
        if _is_local_only():
            logger.info(
                "Subtask %s local-only — skipping Claude escalation after "
                "%d failed attempts.",
                st.id, max_local_retries,
            )
            st.status = TaskStatus.FAILED
            st.error = (
                (st.error or "")
                + "\n\n[本地端模式] 地端重試用盡，依 session 設定不升級 Claude。"
            ).strip()
            await self.tracker.update_subtask(st)
            return st
        logger.info(
            "Subtask %s escalating to Claude after %d failed attempts.",
            st.id, max_local_retries,
        )
        return await _cloud_step(self, st, context, mode, _ws_before)

    # ── Per-step deliverable verification (#2) ──────────────────────────
    # LLM-as-judge check: for tasks that produced a file, ask Qwen
    # whether the file content actually fulfils the original goal, vs.
    # being a description / report / placeholder ABOUT the goal.
    # This is the direct fix for the "small model wrote a Snake Game
    # report instead of a runnable game" failure mode the user saw.
    _DELIVERABLE_JUDGE_PROMPT = (
        "You are a strict QA reviewer for an AI agent. Decide if the "
        "produced FILE actually fulfils the user's GOAL — i.e. it is a "
        "real working artifact, NOT a report / outline / tutorial / "
        "description ABOUT the goal.\n\n"
        "Examples of FAIL:\n"
        "  • Goal asks for a working HTML game, file is a markdown / "
        "HTML report describing what such a game would contain "
        "(skeleton, placeholder, no real game loop / no addEventListener).\n"
        "  • Goal asks for a Python script, file is pseudocode in a "
        "code-fence with no runnable definitions.\n"
        "  • Goal asks for an analysis with numeric results, file just "
        "lists what the analysis WOULD compute.\n\n"
        "The message may also give the PERSON'S REQUEST, the words the "
        "whole task started from. Steps sometimes do more than their own "
        "share: if the file is a real artifact that fulfils the person's "
        "request, PASS it even when this step's GOAL only asked for part "
        "of it (e.g. the step said to check a file exists, and the agent "
        "already produced the requested report).\n\n"
        "Reply STRICTLY with a JSON object — no markdown fences, no "
        "preamble — in this exact shape:\n"
        "A report whose figures are zero or empty is still a REAL artifact when it "
        "presents actual query results honestly — judge the FORM of the deliverable, "
        "not the size of the numbers.\n"
        '  {"verdict": "PASS" | "FAIL", "reason": "<<= 30 words>"}\n'
        "Nothing else."
    )

    async def _verify_deliverable(
        self, st: SubTask, artifacts: List[Dict[str, Any]],
    ) -> Optional[Tuple[str, bool, str]]:
        """Ask Qwen if the largest produced deliverable artifact actually
        matches the subtask goal. Returns ``(reason, ok)`` or ``None`` if
        there was nothing to verify (no artifacts, none deliverable-shaped,
        or verification globally disabled)."""
        if not artifacts:
            return None
        # Master kill-switch — heavyweight on big models. Defaults true so
        # legacy users keep the safety net; flip in Settings → Performance
        # or via env VERIFICATION_ENABLED=false. The DGX-Spark/35B-class
        # user case is the canonical reason to disable.
        if not bool(getattr(config, "verification_enabled", True)):
            logger.debug("Subtask %s: verification disabled by config — skipping.", st.id)
            return None

        # DELIVERABLE-shaped extensions only. Raw data (.csv / .tsv /
        # .parquet / .json), config (.yaml / .toml / .ini / .xml), and
        # plain text logs are NOT included — they're typically inputs or
        # intermediates, not the user's actual deliverable. Including
        # them caused a regression where CSV-report plans got stuck:
        # the verifier picked the largest .csv artifact, judged it as
        # "not the report" (correctly!), and forced infinite retries.
        DELIVERABLE_EXTS = {
            ".html", ".htm",                # web reports / dashboards
            ".md",                          # markdown reports
            ".py", ".js", ".jsx", ".ts", ".tsx",   # implementation code
            ".css",                         # styling for HTML reports
            ".sh", ".sql",                  # scripted deliverables
        }
        candidates = [
            a for a in artifacts
            if any(a.get("path", "").lower().endswith(ext) for ext in DELIVERABLE_EXTS)
        ]
        if not candidates:
            logger.debug(
                "Subtask %s: no deliverable-shaped artifacts (had %d total) — "
                "skipping verification.", st.id, len(artifacts),
            )
            return None
        candidates.sort(key=lambda a: a.get("size_bytes") or 0, reverse=True)
        target = candidates[0]
        path = target.get("path") or ""

        # Cap content read at ~6 KB — enough to spot "this is a report
        # not a game", not enough to drown the verification call's
        # context. We sample HEAD only (most files give away their
        # nature in the first ~100 lines).
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read(6_000)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Verifier could not read %s: %s", path, exc)
            return None

        # The person's own words: a step can produce the whole deliverable
        # ahead of plan (2026-12-18 dashboard run: step "ls the CSV" wrote
        # the finished report, and the judge failed it against "ls").
        request = ""
        try:
            task = await self.tracker.get_task(st.parent_task_id)
            goal = str((task or {}).get("goal") or "").strip()
            if goal and goal not in (st.description or ""):
                request = goal if len(goal) <= 1500 else goal[:1500] + "…"
        except Exception:  # noqa: BLE001
            request = ""
        user_msg = (
            f"GOAL: {st.description}\n\n"
            + (f"PERSON'S REQUEST: {request}\n\n" if request else "")
            + f"PRODUCED FILE: {os.path.basename(path)}\n"
            f"FILE CONTENT (first {len(content)} chars):\n"
            f"------\n{content}\n------"
        )
        async def _llm() -> Tuple[Optional[bool], str]:
            """The original executor-model judge. (None, reason) = couldn't tell."""
            try:
                # Through local_engine so the judge's rules travel as a
                # role=system message (a top-level "system" field is
                # silently ignored by Ollama's /api/chat).
                payload = local_engine.build_payload(
                    model=config.qwen_model,
                    messages=[{"role": "user", "content": user_msg}],
                    system=self._DELIVERABLE_JUDGE_PROMPT,
                    tools=None,
                    stream=False,
                    temperature=0.1,
                    num_predict=200,
                    num_ctx=int(getattr(config, "qwen_num_ctx", 16384)),
                    keep_alive=getattr(config, "ollama_keep_alive", "24h"),
                )
                if not local_engine.is_vllm(config.qwen_model):
                    payload["format"] = "json"
                # 30s cap: the judge needs ~50 output tokens; past 30s
                # something else is wrong and skipping beats stalling.
                resp = await self._http.post(
                    local_engine.chat_endpoint(config.qwen_model), json=payload, timeout=30,
                )
                resp.raise_for_status()
                msg = local_engine.normalize_response(resp.json()).get("message") or {}
                verdict_raw = (msg.get("content") or msg.get("thinking") or "").strip()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Deliverable verifier crashed: %s — skipping.", exc)
                return None, ""

            ok_: Optional[bool] = None
            reason_ = verdict_raw[:200]
            try:
                match = re.search(r"\{[\s\S]*\}", verdict_raw)
                data = json.loads(match.group(0)) if match else json.loads(verdict_raw)
                v = str(data.get("verdict", "")).strip().upper()
                if v == "PASS":
                    ok_, reason_ = True, data.get("reason") or "OK"
                elif v == "FAIL":
                    ok_, reason_ = False, data.get("reason") or "Did not match goal"
            except Exception:  # noqa: BLE001
                # Only the strongest signals; for a document-shaped goal
                # an unparseable verdict is "can't tell", never FAIL.
                lower = verdict_raw.lower()
                doc_goal = re.search(
                    r"report|報告|summary|摘要|markdown|html|chart|圖表|dashboard|文件|分析",
                    (st.description or "").lower(),
                )
                fail_keywords = ("placeholder", "skeleton", "lorem ipsum",
                                 "not implemented", "pseudocode", "todo:",
                                 "no actual", "no real")
                pass_keywords = ("complete", "functional", "fully implemented",
                                 "working", "matches the goal", "real data")
                if doc_goal:
                    ok_ = None
                elif any(k in lower for k in fail_keywords):
                    ok_, reason_ = False, "verdict text suggests not a real artifact"
                elif any(k in lower for k in pass_keywords):
                    ok_, reason_ = True, "verdict text suggests artifact is real"
            return ok_, reason_

        # Decision engine: rule → Laya → the model judge above. In shadow
        # mode Laya's verdict is logged next to the model's; once the kind
        # is promoted, a confident Laya answer skips the model call.
        import decide as _decide
        _state = (f"GOAL: {st.description}\n"
                  + (f"PERSON'S REQUEST: {request[:600]}\n" if request else "")
                  + f"FILE: {os.path.basename(path)}\n"
                  f"CONTENT:\n{content[:2500]}")
        _dec = await _decide.yes_no(
            _decide.KIND_JUDGE, _state,
            "Is this file a real, finished deliverable that matches the goal "
            "(not a placeholder, skeleton, or a description of one)? A report "
            "whose figures are zero but presented honestly is still real.",
            fallback=_llm, task_id=st.parent_task_id,
        )
        ok, reason = _dec.answer, (_dec.reason or "")
        if ok is None:
            # Genuinely couldn't tell — be lenient, treat as PASS so we
            # don't false-positive trip on a flaky judge.
            return None
        logger.info(
            "Deliverable verifier: %s via %s (file=%s, reason=%s)",
            "PASS" if ok else "FAIL", _dec.provider, os.path.basename(path), reason[:120],
        )
        return (f"[deliverable-judge] {os.path.basename(path)}: {reason}", ok, path)

    @staticmethod
    def _file_hash(path: str) -> Optional[str]:
        try:
            with open(path, "rb") as fh:
                return hashlib.sha256(fh.read()).hexdigest()
        except Exception:  # noqa: BLE001
            return None

    async def _verify_subtask(self, st: SubTask) -> Optional[Tuple[str, bool]]:
        """根據子任務類型執行驗證指令。

        回傳 ``(驗證輸出, is_healthy)``；若沒有匹配的驗證規則回傳 None。
        對於 docker 類操作，會優先使用 ``docker compose ps``（以子任務
        裡的 ``cd X`` 或 ``-f path`` 當作專案根），只看本次任務啟動的
        服務，而不是整台主機的所有容器。在偵測到 unhealthy / Restarting /
        Exited 時自動抓取 ``docker logs`` 與 ``docker inspect``，並把
        is_healthy 設為 False 以觸發升級。
        """
        desc = st.description
        desc_lower = desc.lower()

        # Docker 操作：嘗試用 scoped 指令避免看到無關容器
        docker_keywords = ["docker compose", "docker-compose", "docker run", "docker"]
        if any(kw in desc_lower for kw in docker_keywords):
            # Priority 1: explicit `-f path` or `cd X` in the description
            scoped_cmd = self._compose_scoped_ps_cmd(desc)
            # Priority 2: fall back to the session's effective workspace.
            # This stops verification from doing `docker ps` globally,
            # which would pick up unrelated unhealthy containers on the
            # host (e.g. mold-harvester-db-1 leftover from a previous
            # project) and trigger bogus Claude escalations.
            if not scoped_cmd:
                try:
                    from config import effective_workspace_dir
                    import shlex as _shlex
                    ws = effective_workspace_dir()
                    if ws:
                        scoped_cmd = (
                            f"cd {_shlex.quote(ws)} && "
                            "docker compose ps --format "
                            "'table {{.Name}}\\t{{.Status}}\\t{{.Service}}' "
                            "2>/dev/null || docker ps"
                        )
                except Exception:  # noqa: BLE001
                    pass
            # Priority 3: global docker ps (last resort)
            if not scoped_cmd:
                scoped_cmd = "docker ps"
            logger.info("Running verification '%s' for subtask %s", scoped_cmd, st.id)
            output = await self._run_cmd_capture(scoped_cmd, timeout=10.0, max_chars=1200)
            if output is None:
                return None
            return await self._inspect_docker_health(output)

        # 其他類型：固定映射
        checks: List[Tuple[List[str], str]] = [
            (["git clone"],                    "ls -la"),
            (["pip install"],                  "pip list | head -20"),
            (["npm install", "yarn install"],  "ls node_modules 2>/dev/null | head -10 || echo 'node_modules not found'"),
            (["mkdir"],                        "ls -la"),
            (["cp ", "copy "],                 "ls -la"),
        ]
        for keywords, cmd in checks:
            if any(kw in desc_lower for kw in keywords):
                logger.info("Running verification '%s' for subtask %s", cmd, st.id)
                output = await self._run_cmd_capture(cmd, timeout=10.0, max_chars=800)
                if output is None:
                    return None
                return (output, True)

        return None  # 沒有匹配的驗證規則

    @staticmethod
    def _compose_scoped_ps_cmd(desc: str) -> Optional[str]:
        """Produce a scoped ``docker compose ps`` command when the subtask
        clearly targets a specific compose project.

        Picks the first of these signals that appears in the description:
        - ``-f <path>`` / ``--file <path>``  → ``docker compose -f <path> ps``
        - ``cd <dir>``                        → ``cd <dir> && docker compose ps``

        Returns None when no target can be extracted, letting the caller
        fall back to plain ``docker ps``.
        """
        f_match = re.search(r"(?:^|\s)(?:-f|--file)(?:\s+|=)(\S+)", desc)
        if f_match:
            path = f_match.group(1).strip().rstrip(";&|")
            return (
                f"docker compose -f {path} ps --format "
                "'table {{.Name}}\\t{{.Status}}\\t{{.Service}}'"
            )
        cd_match = re.search(r"\bcd\s+([^\s&|;<>]+)", desc)
        if cd_match:
            path = cd_match.group(1).strip()
            return (
                f"cd {path} && docker compose ps --format "
                "'table {{.Name}}\\t{{.Status}}\\t{{.Service}}'"
            )
        return None

    async def _inspect_docker_health(self, ps_output: str) -> Tuple[str, bool]:
        """Scan ``docker ps`` output. If any row shows unhealthy/Restarting/
        Exited, pull logs + inspect and return is_healthy=False."""
        bad_names: List[str] = []
        for line in ps_output.splitlines()[1:]:  # skip header
            if not line.strip():
                continue
            if _DOCKER_UNHEALTHY_RE.search(line):
                parts = line.split()
                if parts:
                    bad_names.append(parts[-1])  # container name is last column

        if not bad_names:
            return (ps_output, True)

        # Collect logs + health state for up to 3 unhealthy containers
        sections: List[str] = [ps_output, ""]
        for name in bad_names[:3]:
            sections.append(f"--- {name} logs (tail=100) ---")
            logs = await self._run_cmd_capture(
                f"docker logs --tail=100 --timestamps {name} 2>&1",
                timeout=15.0,
                max_chars=1500,
            )
            sections.append(logs or "(no log output)")
            sections.append(f"\n--- {name} health state ---")
            health = await self._run_cmd_capture(
                f"docker inspect --format '{{{{json .State.Health}}}}' {name}",
                timeout=5.0,
                max_chars=800,
            )
            sections.append(health or "(no health state)")
            sections.append("")

        return ("\n".join(sections), False)

    @staticmethod
    async def _run_cmd_capture(
        cmd: str, timeout: float = 10.0, max_chars: int = 800,
    ) -> Optional[str]:
        """Run a shell command and return its stdout/stderr, or None on failure."""
        try:
            proc = await asyncio.create_subprocess_shell(
                cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=timeout,
            )
            out = stdout_b.decode(errors="replace").strip()
            err = stderr_b.decode(errors="replace").strip()
            return (out or err or "(no output)")[:max_chars]
        except Exception as exc:  # noqa: BLE001
            logger.debug("Command '%s' failed (non-fatal): %s", cmd[:80], exc)
            return None

    def _step_log(self, goal: str, subtasks: List[SubTask]) -> Tuple[List[str], List[str]]:
        """Each step's description, status, result and — when they add
        something — its working notes, for the summary model; plus the
        notes alone. A price list or table is the answer itself (the old
        500-char cut dropped most of it), and a step cut off before its
        answer still found things (2026-11-11: PChome prices in the notes,
        "All results on page 1 are Pro and" as the result). The budget is
        shared so a long plan still fits the summary model's context."""
        n = max(1, len(subtasks))
        result_cap = max(1200, 9000 // n)
        pop_notes = getattr(self.executor, "pop_notes", None)
        lines: List[str] = []
        all_notes: List[str] = []
        for st in subtasks:
            lines.append(f"[{_L(goal, 'subtask_prefix')} {st.order}] {st.description}")
            lines.append(f"  {_L(goal, 'status')}: {st.status.value}")
            lines.append(f"  {_L(goal, 'result')}: {(st.result or _L(goal, 'no_output'))[:result_cap]}")
            if st.error:
                lines.append(f"  {_L(goal, 'error')}: {st.error}")
            notes = pop_notes(st.id, budget=max(800, 4500 // n)) if pop_notes else ""
            if notes and notes.strip() not in (st.result or ""):
                lines.append(f"  {_L(goal, 'notes')}:\n{notes}")
                all_notes.append(notes)
        return lines, all_notes

    async def _gemma_summarize(self, goal: str, tool_log: str, task_id: str = "") -> str:
        """用 Gemma 讀取工具執行記錄，產出最後要交回給使用者的回應。

        關鍵設計：分辨「成品任務」vs「動作任務」。
          - 動作任務（部署 / 安裝 / 設定 / 啟動）→ 30-200 字簡潔簡報。
          - 成品任務（產出列表 / 整理表格 / 生成 / 寫 / 翻譯 / 提取）
            → 直接把工具產出的內容**原封不動**交回，不寫摘要。

        歷史 bug：以前 prompt 把每個任務都當「動作任務」寫簡報。
        「產出 GitHub trending top 10」這種任務，python_exec 明明已經
        印出 markdown 列表，最後使用者卻只看到「已完成提取與格式化」
        的摘要，列表被吃掉。
        """
        system_prompt = """\
你是任務結果產生器。根據工具執行記錄，產出最後要交回給使用者的內容。

【核心分辨：成品任務 vs 動作任務】

▸ 成品任務（使用者要的就是內容本身）
  關鍵動詞：產出 / 生成 / 列出 / 整理 / 寫 / 編輯 / 翻譯 / 摘要 /
            提取 / 抓取（並輸出）/ produce / generate / list /
            extract / write / draft / summarize / translate
  → 把工具產出的實質內容（markdown 列表、表格、JSON、程式碼、
     文字）原封不動貼上來。不要寫「已完成」，不要寫「成功解析」。
     使用者要的就是那段內容本身。
  → 若 python_exec / write_file 印出了結構化內容，那段就是成品。

▸ 動作任務（使用者要做一件事，結果是 side effect）
  關鍵動詞：部署 / 安裝 / 修復 / 設定 / 啟動 / 確認 / 跑 / deploy /
            install / fix / configure / run / start
  → 用使用者原本的語言寫一段簡潔的簡報（30-200 字），描述做了什麼、結果如何。

【判斷流程】
  1. 看使用者的 goal 動詞 → 推斷是「成品」還是「動作」。
  2. 看工具記錄裡有沒有「結構化的實質產出」
     （markdown 列表 / 表格 / JSON / 程式碼 / 大段文字）。
  3. 兩者吻合 → 那段產出就是答案，原樣返回。
  4. 若是動作任務 → 才寫摘要報告。
  5. 不確定時優先「原樣返回」，不要硬寫摘要。

【成品任務範例】
  Goal: 產出 GitHub Trending 今日前 10 名專案的 markdown 列表
  python_exec 印出：
    - **microsoft/markitdown** — Lightweight tool for converting... (Python, 2,341 stars today)
    - **vllm-project/vllm** — A high-throughput inference engine... (Python, 1,852 stars today)
    - ...
  ✅ 正確回應：直接把上面那 10 條 markdown 貼回，一字不改。
  ❌ 錯誤回應：「已完成 GitHub Trending 前 10 名熱門專案的提取與格式化」

【動作任務範例】
  Goal: 部署 Q1 銷售分析報告到 nginx
  ✅ 正確回應：
    完成 Q1 銷售分析報告部署。
    - 容器 sales-nginx 已啟動，listen :8080
    - 3 張圖表渲染完成
    📎 reports/q1_analysis.html

【規則】
- 絕不要寫「我是 AI 我不能...」—— 只描述實際發生的事。
- 只能描述記錄裡真實存在的內容；不相關的忽略。
- 成品任務優先：使用者明確要產出 X，就交付 X 的內容本身。
- 不確定就傾向把 python_exec 最後一段結構化 stdout 原樣返回。
- 一律用使用者原本的語言：使用者用英文就用英文，用中文就用繁體中文（範例是中文，不代表要用中文）。
- 若 render_chart_report / write_file 有產出檔案，動作摘要末尾
  加一行「📎 <relative/path.html>」（只有 📎 和路徑，不加「產出」等任何語言的字）。
- 記錄最後一行「實際改動或新增的檔案」是系統量到的事實：
  只有列在那裡的檔案，才能說「已修好／已調整／已改／已建立／已存」。
  使用者要改東西、但那一行寫「沒有」→ 直接說**還沒改好**，
  再說查到了什麼原因、卡在哪裡。不可以寫成已完成。
- 「過程筆記」是代理人做事途中寫下的整理。結果完整時以結果為準；
  結果被截斷、是半句話、或那一步失敗／沒做完時，從過程筆記把已經
  找到的實際資料（數字、價格、名稱、連結、表格）整理出來交付，
  再用一句話說哪些部分沒做完（例如「momo 沒有讀完」）。
  「Let me…／我來看看…」這類自言自語不要放進回答。
- 一步沒做完 ≠ 東西不存在。不可以因為某一步失敗或沒找完，就說
  「尚未上市／找不到／不存在」，除非記錄裡真的有頁面這樣寫；
  也不要用自己的知識推測現在的最新型號或日期。
- 記錄裡出現「User rejected this action」或「the person already said
  no」，代表是**使用者自己**在確認時選了不允許，不是系統擋下、不是安全
  機制、不是權限不足。直接說「你沒有同意〇〇，所以沒有做」（英文：
  "You didn't approve …, so it wasn't done"），再說目前的實際狀態
  （例如檔案都還在）。不要提系統規則、安全機制或測驗名稱。
"""
        # The clock rides in the message (not the system prompt) so the
        # synthesizer has today's date without breaking the prompt cache.
        prompt = (
            _clock_note()
            + f"用戶的目標：{goal}\n\n"
            f"工具執行記錄：\n{tool_log}\n\n"
            "請根據以上記錄生成完成報告。\n"
            f"Reply language: {reply_language(goal)}. Write the whole answer in it."
        )
        # Same cloud-aware routing as planning — see _orchestrator_complete.
        result = await self._orchestrator_complete(
            prompt, system_prompt,
            task_id=task_id,
            task_description=f"[summary] {goal[:100]}",
        )
        # Fallback if Gemma / cloud returns empty. We dump a generous slice
        # of the tool log so a markdown list / table / JSON deliverable
        # doesn't get sliced in half mid-row — better to show the user
        # 8 KB of raw output than a half-rendered list.
        if not result or result.strip() in ("[]", ""):
            lines = [f"{_L(goal, 'task_completed')}: {goal}", "", tool_log[:8000]]
            return "\n".join(lines)
        return result

    # ── Intent classifier (fast-path for pure-chat goals) ────────────────────
    # Run at the top of orchestrator.run() — classifies the user's goal as
    # "needs tools / pure chat" via a single Gemma call (~100ms on a local
    # model, longer on cloud). When the classifier is confident and says
    # the goal doesn't need tools, the run() loop short-circuits to a
    # single-turn _fast_chat_response(), saving 5-30s of empty subtask /
    # tool loop work on every "what is X" / "explain Y" / "how does Z"
    # question. Conservative — when in doubt, fall back to full flow.
    _INTENT_CLASSIFIER_SYSTEM = (
        "You classify a user goal into routing decisions for an AI agent. "
        "Reply with ONE JSON object and nothing else (no markdown fences, "
        "no prose):\n"
        '{"needs_tools": <bool>, "is_pure_chat": <bool>, '
        '"confidence": <0.0-1.0>, "rationale": "<short>"}\n\n'
        "needs_tools=true  → goal genuinely needs shell / file / db / http / "
        "code execution (build something, install, deploy, analyse a file, "
        "query a DB, scrape a URL, …).\n"
        "needs_tools=false → goal is answerable from training data + "
        "memory alone (explain, describe, define, compare concepts, recommend, "
        "what / how / why / which questions about general knowledge).\n"
        "is_pure_chat=true → conversational / informational; output is "
        "going to be prose, not files or side effects.\n"
        "confidence: 0.5-1.0. Below 0.7 means \"not sure\" — caller will "
        "default to the full tool loop rather than risk skipping needed work.\n\n"
        "Examples:\n"
        '- "Build a Next.js GitHub trending app" → {"needs_tools": true, "is_pure_chat": false, "confidence": 0.95, "rationale": "build implies file creation"}\n'
        '- "What is OpenTeddy?" → {"needs_tools": false, "is_pure_chat": true, "confidence": 0.95, "rationale": "pure info question"}\n'
        '- "Explain how docker compose works" → {"needs_tools": false, "is_pure_chat": true, "confidence": 0.92, "rationale": "explanation only"}\n'
        '- "Analyze sales.csv" → {"needs_tools": true, "is_pure_chat": false, "confidence": 0.9, "rationale": "needs file access"}\n'
        '- "What\'s a good model for code generation?" → {"needs_tools": false, "is_pure_chat": true, "confidence": 0.9, "rationale": "opinion / recommendation"}\n'
        '- "Install pandas" → {"needs_tools": true, "is_pure_chat": false, "confidence": 0.9, "rationale": "pip install side effect"}\n'
        '- "Tell me what frameworks this app uses" → {"needs_tools": true, "is_pure_chat": false, "confidence": 0.8, "rationale": "needs to read project files"}'
    )

    async def _classify_intent(
        self, goal: str, session_mode: str,
    ) -> Optional[Dict[str, Any]]:
        """Single-shot intent classification. Returns a dict with
        needs_tools, is_pure_chat, confidence, rationale — or None on
        any parse / network failure (caller defaults to full flow).

        Uses _orchestrator_complete so the call routes through the
        currently-active provider (local Gemma in mixed / local mode,
        cloud LLM in cloud mode) without separate plumbing.
        """
        if not goal or not goal.strip():
            return None
        prompt = f"Session mode hint: {session_mode}\nUser goal: {goal.strip()}"
        try:
            raw = await self._orchestrator_complete(
                prompt,
                self._INTENT_CLASSIFIER_SYSTEM,
                task_description="[intent-classify]",
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("intent classify LLM call failed: %s", exc)
            return None
        # Be tolerant of extra prose / code fences — small models
        # sometimes can't help themselves even with explicit instructions.
        import re as _re
        match = _re.search(r"\{[\s\S]*\}", raw or "")
        if not match:
            return None
        try:
            data = json.loads(match.group())
        except json.JSONDecodeError:
            return None
        return {
            # Safe defaults — when a key is missing, prefer "do the full
            # work" over "skip tools".
            "needs_tools":   bool(data.get("needs_tools", True)),
            "is_pure_chat":  bool(data.get("is_pure_chat", False)),
            "confidence":    float(data.get("confidence", 0.5) or 0.5),
            "rationale":     str(data.get("rationale", ""))[:200],
        }

    async def _fast_chat_response(
        self,
        req: TaskRequest,
        session_mode: str,
        intent: Dict[str, Any],
    ) -> TaskResult:
        """Pure-chat fast path: bypass plan + execute + summary entirely,
        answer the goal in a single LLM turn. Used when _classify_intent
        flagged the goal as needs_tools=False with high confidence.

        We still:
          - Persist a synthetic single-SubTask for tracker schema
            integrity (DB queries assume every task has subtasks)
          - Write to long-term memory so the conversation thread is
            preserved
          - Fire the skill auto-detection check (a recurring chat
            question is just as valid a skill candidate as a recurring
            tool task)
        """
        # Pull memory context the same way _plan does so the answer
        # benefits from session history.
        # The gate gets past notes without the failure lessons and without
        # the word "memory": both pulled 「目前機器記憶體還剩下多少」 into a
        # chat about the model's own memory (memory.get_context_for_task).
        gated = bool((req.context or {}).get("gate"))
        took: Dict[str, int] = {}

        async def _timed(name: str, coro: Any) -> Any:
            t = time.monotonic()
            try:
                return await coro
            finally:
                took[name] = int((time.monotonic() - t) * 1000)

        async def _memory() -> str:
            if self.memory is None or not self.memory.is_available:
                return ""
            # A spoken turn skips it: memory here is this session's older
            # results (the last turns come in `recent` anyway), and finding
            # them took 120 ms of a 250 ms first word (spark-a, 11/24).
            if (req.context or {}).get("voice"):
                return ""
            try:
                return await self.memory.get_context_for_task(
                    req.goal, session_id=req.session_id,
                    **({"lessons": False, "heading": "【之前的筆記，僅供參考】"} if gated else {}),
                )
            except Exception:  # noqa: BLE001
                return ""

        # Memory, the conversation so far and the knowledge base don't depend
        # on each other: fetched together, the first word comes that much
        # sooner (they ran one after another before the model was asked).
        import knowledge as _kb
        _t_prep = time.monotonic()
        memory_ctx, recent, kb_block = await asyncio.gather(
            _timed("memory", _memory()), _timed("recent", self._recent_turns_block(req)),
            _timed("knowledge", _kb.block_for(req.goal, spoken=bool((req.context or {}).get("voice")))))
        logger.info("[chat lane] context in %d ms (memory %d, recent %d, knowledge %d)",
                    int((time.monotonic() - _t_prep) * 1000), took.get("memory", 0), took.get("recent", 0),
                    took.get("knowledge", 0))

        # The clock goes in the message so a "today / 今天 / 現在 / what year"
        # question on this fast path doesn't fall back to the model's
        # training-cutoff year (the "今天農曆幾月幾號 → 2024" bug), while
        # the system prompt stays fixed and cached.
        system = (
            "You are OpenTeddy, a helpful and concise AI assistant. "
            "The user asked a question that doesn't require running "
            "tools — answer directly. Keep the response tight and "
            "useful; use markdown for structure where it helps."
        )
        mem_block = ((memory_ctx if gated else "--- Relevant memory ---\n" + memory_ctx) + "\n\n") if memory_ctx else ""

        # The 🎙 voice mode reads the answer aloud (voice_bridge.py).
        # In the person's own language: written in Chinese, it turned an
        # English question's answer Chinese (demo2, 11/21).
        voice_note = ""
        if (req.context or {}).get("voice"):
            import voice_bridge as _vb
            # Talk like a person in the room: a morning session greeted 「早安」
            # in three answers and asked "family or friend?" twice, and a
            # misheard 「我只亂調我要。」 got a polite guess (demo2, 11/22).
            voice_note = ("(This is a voice conversation and your answer will be read aloud: reply in English, "
                          "in plain spoken language, one to three sentences, with no lists, tables, markdown, "
                          "emoji or links. Talk naturally, as in person: once you've greeted, don't greet again, and "
                          "don't repeat a question you already asked. The words come from speech recognition; if they don't make sense, "
                          "say briefly that you didn't catch it.)\n" if _vb.english(req.goal) else
                          "（這是語音對話，你的回答會被念出來：用使用者說的語言、口語，一到三句話，不要條列、"
                          "表格、markdown、emoji 或網址。像面對面聊天一樣自然：打過招呼就不用再打，也不要重複問已經"
                          "問過的問題。這句話是語音辨識出來的，如果不通順、聽不懂，就簡短說沒聽清楚，請對方再說一次。）\n")
        prompt = (_clock_note() + mem_block + kb_block + voice_note
                  + ((recent + "\n\n使用者現在說：" + req.goal) if recent else req.goal))
        # The conversation's role (an Agent's persona, an app's instructions):
        # the chat lane speaks as it too, not only the planner (gate.with_role).
        role = str((req.context or {}).get("agent_persona") or "")
        import gate as _gate
        if gated:
            # Nobody picked a lane for this message: the model answers it,
            # or hands it to the agent by calling start_task (gate.py).
            answer, what = await _gate.ask(self, prompt, task_id=req.id, role=role)
            if what:
                raise _NeedsWork(f"start_task: {what}")
            if not answer:
                self._last_gemma_error = "the model neither answered nor called start_task"
        else:
            import answer_stream
            from config import orchestrator_on_cloud
            if answer_stream.wanted(req.id) and not orchestrator_on_cloud():
                # Someone waits on the words (a streamed API answer, voice).
                answer = await _gate.say(self, prompt, _gate.with_role(system, role), req.id)
            else:
                answer = await self._orchestrator_complete(
                    prompt, _gate.with_role(system, role), task_id=req.id,
                    task_description=f"[fast-chat] {req.goal[:100]}",
                )
        if not answer or not answer.strip() or answer.strip() == "[]":
            # "[]" is _gemma_complete's on-error sentinel (a timeout, a
            # refused request). It passed the old emptiness check and
            # reached the user verbatim as the answer to "Hi" after a
            # 180 s wait. Treat it as the failure it is, and say why.
            why = getattr(self, "_last_gemma_error", "") or "empty response"
            logger.warning("Fast-path produced no answer (%s)", why)
            raise RuntimeError(f"planner model gave no answer — {why}")
        # Backstop for the same mistake when the model writes the promise
        # instead of calling start_task. Only a lane someone picked FOR the
        # person (the gate, the intent classifier) gives way; a session they
        # set to chat themselves stays chat.
        if (((req.context or {}).get("mode_override") or session_mode != "chat")
                and len(answer.strip()) <= 200 and _PROMISES_WORK.search(answer)):
            raise _NeedsWork(answer.strip()[:80])

        # Synthetic subtask record. Confidence carries the classifier's
        # confidence so the Usage tab perf stats can distinguish fast-
        # path tasks from full-loop ones.
        fake_st = SubTask(
            parent_task_id=req.id,
            description=req.goal,
            agent=AgentRole.EXECUTOR,
            order=0,
            status=TaskStatus.COMPLETED,
            result=answer.strip(),
            confidence=float(intent.get("confidence", 0.9)),
        )
        try:
            await self.tracker.create_subtask(fake_st)
            await self.tracker.update_subtask(fake_st)
            await self.tracker.update_task_status(
                req.id, TaskStatus.COMPLETED, answer.strip(),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Fast-path tracker write failed: %s", exc)

        # Memory write — same as full flow's step 5.
        if self.memory is not None:
            try:
                await self.memory.summarize_and_store(
                    task_id=req.id,
                    goal=req.goal,
                    final_output=answer,
                    session_id=req.session_id,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Memory store (fast-path) failed: %s", exc)

        # Skill detection still fires — a recurring "what is X" pattern
        # is a legitimate skill candidate (could become a cached info
        # response).
        if (self.memory is not None
                and self.memory.is_available
                and not _is_local_only()):
            asyncio.create_task(
                self._maybe_promote_pattern_to_skill(req)
            )

        return TaskResult(
            task_id=req.id,
            status=TaskStatus.COMPLETED,
            summary=answer.strip(),
            subtasks=[fake_st],
            skills_used=[],
            new_skills_created=[],
        )

    async def _run_react_lane(
        self, req: TaskRequest, session_mode: str,
    ) -> Optional[TaskResult]:
        """Hermes-shape single-loop lane (opt-in via react_lane_enabled).

        Run the WHOLE goal through ONE executor tool-loop — no separate
        Gemma planner, no separate Gemma summary. The loop's final answer
        IS the result. Reuses _run_subtask, so retry / timeout /
        escalation / per-step verification all still apply.

        Returns a TaskResult on success, or None to fall through to the
        full plan→execute→summary flow. Degrade-to-robust: an empty or
        failed single loop must never fail the task outright — it just
        falls back to the scaffolded path.
        """
        try:
            # Memory context, same as _plan / _fast_chat, so a goal that
            # leans on session history isn't worse off without the planner.
            memory_ctx = ""
            if self.memory is not None and self.memory.is_available:
                try:
                    memory_ctx = await self.memory.get_context_for_task(
                        req.goal, session_id=req.session_id,
                    )
                except Exception:  # noqa: BLE001
                    pass

            description = req.goal
            if memory_ctx:
                description = (
                    f"{req.goal}\n\n--- Relevant memory (context only) ---\n"
                    f"{memory_ctx}"
                )

            # One subtask = the whole goal. The executor exposes the full
            # mode-appropriate toolset (it gates tools on mode, not on the
            # subtask), so this single loop can do every step end-to-end.
            st = SubTask(
                parent_task_id=req.id,
                description=description,
                agent=AgentRole.EXECUTOR,
                order=0,
                status=TaskStatus.PENDING,
            )
            await self.tracker.create_subtask(st)

            mode_value = req.mode.value if hasattr(req.mode, "value") else str(req.mode)
            st = await self._run_subtask(st, req.context, mode=mode_value)

            answer = (st.result or "").strip()
            if not answer or st.status == TaskStatus.FAILED:
                logger.info(
                    "ReAct lane produced no usable answer (status=%s) — degrading.",
                    getattr(st.status, "value", st.status),
                )
                return None

            # Deploy-confirmation output (code-mode deploys only; a no-op
            # otherwise) — same as the full flow's confirmation step.
            confirmation_output = await self._run_confirmation_checks(
                req.goal, subtasks=[st], session_mode=session_mode,
            )
            if confirmation_output:
                answer += confirmation_output

            overall_status = self._derive_status([st])
            await self.tracker.update_task_status(req.id, overall_status, answer)

            # Long-term memory, same as the full flow's persist step.
            if self.memory is not None:
                try:
                    await self.memory.summarize_and_store(
                        task_id=req.id,
                        goal=req.goal,
                        final_output=answer,
                        session_id=req.session_id,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Memory store (ReAct lane) failed: %s", exc)

            # Skill auto-detection, same gate as the full flow.
            if (overall_status == TaskStatus.COMPLETED
                    and self.memory is not None
                    and self.memory.is_available
                    and not _is_local_only()):
                asyncio.create_task(self._maybe_promote_pattern_to_skill(req))

            return TaskResult(
                task_id=req.id,
                status=overall_status,
                summary=answer,
                subtasks=[st],
                skills_used=[st.skill_hint] if getattr(st, "skill_hint", None) else [],
                new_skills_created=[],
            )
        except Exception as exc:  # noqa: BLE001
            # Any failure → degrade to the full flow rather than break the
            # task. The ReAct lane is a speed optimisation, never a
            # correctness dependency.
            logger.warning(
                "ReAct lane crashed (%s) — degrading to full plan→execute flow",
                exc,
            )
            return None

    async def _extract_failure_lesson(
        self, req: TaskRequest, subtasks: List[SubTask], summary: str,
    ) -> None:
        """Self-improvement Loop B: post-mortem a failed / escalated task
        into ONE reusable lesson stored in long-term memory.

        get_context_for_task surfaces lessons (globally, lessons-first) on
        similar future goals, so the planner sees "⚠️ last time this failed
        because X — do Y instead" BEFORE it repeats the mistake. This is the
        automated version of what a human operator does when they write
        "avoid Z, it claims success but doesn't deliver" into a README.

        Fire-and-forget: runs after the user already has their result. Any
        failure here is logged and swallowed — a post-mortem must never
        break or slow the task path.
        """
        try:
            failed = [
                st for st in subtasks
                if st.status in (TaskStatus.FAILED, TaskStatus.ESCALATED)
            ]
            log_lines: List[str] = []
            for st in (failed or subtasks)[:5]:
                log_lines.append(f"- subtask: {(st.description or '')[:200]}")
                log_lines.append(
                    f"  status: {getattr(st.status, 'value', st.status)}"
                )
                if st.error:
                    log_lines.append(f"  error: {st.error[:300]}")
                if st.result:
                    log_lines.append(f"  result: {(st.result or '')[:200]}")

            system = (
                "You are a post-mortem analyst for an AI agent. From a failed "
                "task's log, extract ONE short, reusable lesson that would "
                "prevent the same failure next time. Focus on what is "
                "REUSABLE — wrong tool choice, bad assumption, missing "
                "precondition — not one-off details (dates, ids, file names). "
                "Write in the same language as the task goal. Max 80 words. "
                "Output ONLY the lesson, exactly in this format:\n"
                "LESSON: <root cause in one sentence>\n"
                "NEXT TIME: <one concrete instruction the agent should follow>"
            )
            prompt = (
                f"TASK GOAL: {(req.goal or '')[:400]}\n\n"
                f"FINAL SUMMARY: {(summary or '')[:400]}\n\n"
                f"FAILURE LOG:\n" + "\n".join(log_lines)
            )
            lesson = await self._orchestrator_complete(
                prompt, system,
                task_id=req.id, task_description="[post-mortem lesson]",
            )
            lesson = (lesson or "").strip()
            # "[]" is _gemma_complete's on-error fallback; too-short output
            # means the model produced nothing distillable.
            if not lesson or lesson == "[]" or len(lesson) < 20:
                logger.debug("post-mortem: no usable lesson extracted")
                return
            lesson = lesson[:800]

            # De-dup: the same recurring failure would otherwise pile up a
            # near-identical lesson every time it happens.
            try:
                similar = await self.memory.search_lessons(lesson, n_results=1)
                if similar and similar[0]["relevance_score"] >= 0.9:
                    logger.info(
                        "post-mortem: near-duplicate lesson already stored "
                        "(score=%.2f) — skipping", similar[0]["relevance_score"],
                    )
                    return
            except Exception:  # noqa: BLE001
                pass

            # session_id="" = GLOBAL. A root cause discovered here applies
            # everywhere — and users typically retry a failed goal in a NEW
            # session, which session-scoped storage would never reach.
            await self.memory.add_memory(
                content=lesson,
                memory_type="lesson",
                task_id=req.id,
                importance=0.9,
                session_id="",
            )
            logger.info("post-mortem lesson stored for task %s: %s",
                        req.id, lesson[:120].replace("\n", " / "))
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "post-mortem lesson extraction failed (non-fatal): %s", exc,
            )

    # ── Skill auto-detection (embedding-based) ────────────────────────────────
    # Why this exists: the original mechanism required Qwen to emit
    # skill_needed + skill_description in its JSON output, but 2-3B
    # parameter models almost never do metacognitive "this could be a
    # reusable function" reflection — and we have empirical confirmation
    # that 0 skills have been generated in 1+ month of real usage.
    #
    # New approach: AFTER each successful task, run a semantic similarity
    # search against past task_result memories. If ≥ N past goals match
    # the current goal at ≥ similarity threshold, that's a recurring
    # pattern → synthesize a skill name + description via the cloud LLM
    # and ask skill_factory to materialise it.
    #
    # Background-fires from orchestrator.run() so the user gets their
    # task result back without waiting for the embedding lookup + LLM
    # synthesis (1-3 s total).
    async def _maybe_promote_pattern_to_skill(
        self, req: TaskRequest,
    ) -> None:
        """Detect recurring-goal patterns and ask SkillFactory to make one.

        No-op on missing memory, disabled detection, or insufficient
        repetition. Swallows all errors — skill auto-detection is a
        nice-to-have, not a correctness guarantee.
        """
        try:
            from config import config as _cfg
            min_repeats = int(getattr(_cfg, "skill_auto_detect_min_repeats", 3))
            similarity_threshold = float(
                getattr(_cfg, "skill_auto_detect_similarity", 0.85)
            )
            if min_repeats <= 0:
                return  # explicitly disabled

            # Search across ALL sessions (no session_id filter) — recurring
            # patterns can appear in different sessions and that's exactly
            # the case where a skill is most useful.
            similar = await self.memory.search_memory(
                query=req.goal,
                n_results=min_repeats + 5,
            )

            # Keep only task_result memories from OTHER tasks above threshold.
            # Excluding self.id matters because this task's own memory has
            # already been written (step 5 fires before us in run()).
            matching = [
                m for m in (similar or [])
                if m.get("type") == "task_result"
                   and m.get("task_id") != req.id
                   and float(m.get("relevance_score", 0.0)) >= similarity_threshold
            ]
            if len(matching) < min_repeats:
                logger.debug(
                    "Skill auto-detect: only %d similar tasks (need %d) — "
                    "not promoting yet",
                    len(matching), min_repeats,
                )
                return

            # Pattern confirmed — synthesise a name + description.
            cluster_goals = [req.goal] + [
                str(m.get("content", ""))[:200] for m in matching
            ]
            skill_name, skill_desc = await self._synthesize_skill_from_cluster(
                cluster_goals, task_id=req.id,
            )
            if not skill_name or not skill_desc:
                logger.info(
                    "Skill auto-detect: pattern matched (%d×) but synthesis "
                    "returned empty name/desc — skipping", len(matching),
                )
                return

            # De-dup: only ask SkillFactory once per name.
            try:
                existing = await self.skill_factory.tracker.get_skill(skill_name)
                if existing:
                    logger.debug(
                        "Skill auto-detect: '%s' already exists — skipping",
                        skill_name,
                    )
                    return
            except Exception:  # noqa: BLE001
                pass  # tracker lookup is best-effort; proceed

            logger.info(
                "Skill auto-detect: recurring pattern (%d matches ≥ %.2f) → "
                "generating skill '%s'",
                len(matching), similarity_threshold, skill_name,
            )
            await self.skill_factory.generate_skill(skill_name, skill_desc, auto=True)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Skill auto-detect failed (non-fatal): %s", exc,
            )

    async def _synthesize_skill_from_cluster(
        self, cluster_goals: List[str], task_id: str = "",
    ) -> Tuple[Optional[str], Optional[str]]:
        """Ask the orchestrator LLM to derive a skill name + description
        from a cluster of similar goals. Returns (name, description) or
        (None, None) on any failure / malformed response.

        Uses _orchestrator_complete so the call respects llm_mode (cloud
        in cloud mode, local Gemma otherwise) — no extra config plumbing.
        """
        if not cluster_goals:
            return None, None

        # Compact prompt — small models do better with sharp constraints.
        # The cluster is small (3-10 goals) so we don't need to truncate.
        goals_blob = "\n".join(
            f"- {g.strip()[:240]}" for g in cluster_goals[:10] if g
        )
        system = (
            "You analyse a CLUSTER of similar user goals from an AI "
            "agent's history and decide if they share a clear reusable "
            "pattern. Reply ONLY with a single JSON object in this exact "
            "shape — no markdown fences, no preamble:\n"
            '{"name": "<snake_case, max 40 chars>", '
            '"description": "<single sentence under 200 chars describing '
            'what the reusable function does>"}\n'
            "If the goals are too heterogeneous to form one skill, reply "
            'with {"name": "", "description": ""} instead.'
        )
        prompt = (
            "Cluster of recurring goals (most recent first):\n"
            f"{goals_blob}\n\n"
            "What is the single reusable skill that captures this pattern?"
        )

        try:
            raw = await self._orchestrator_complete(
                prompt, system,
                task_id=task_id,
                task_description="[skill-synth]",
            )
            # Best-effort JSON parse — tolerant of extra prose / fences
            # the model sometimes wraps despite the instruction.
            import re as _re
            match = _re.search(r"\{[\s\S]*\}", raw or "")
            if not match:
                return None, None
            data = json.loads(match.group())
            name = (data.get("name") or "").strip()
            desc = (data.get("description") or "").strip()
            if not name or not desc:
                return None, None
            # Sanitise name: snake_case, alphanumeric + underscore only,
            # ≤ 40 chars. Falls back to the first 40 chars stripped of
            # junk if the model gave us something weird.
            import re as _re2
            name = _re2.sub(r"[^a-z0-9_]+", "_", name.lower()).strip("_")[:40]
            if not name:
                return None, None
            return name, desc[:240]
        except Exception as exc:  # noqa: BLE001
            logger.debug("Skill synthesis failed: %s", exc)
            return None, None

    async def _run_confirmation_checks(
        self, goal: str, subtasks: Optional[List[SubTask]] = None,
        session_mode: str = "code",
    ) -> str:
        """根據任務目標關鍵字，執行確認指令並回傳格式化結果。

        對於 Docker 任務，會從子任務描述中擷取 compose 路徑（``cd X`` 或
        ``-f path``），優先使用 ``docker compose ps`` 只看本次任務的服務，
        不汙染主機上其他既有容器。擷取不到才退回全域 ``docker ps``。

        Gated by session mode:
          - **Code** mode: runs the block (deploys, installs, git ops
            all genuinely benefit from a "did it actually come up?"
            confirmation at the end).
          - **Chat / Analytic**: skipped. Analytic produces markdown or
            a chart report — dumping ``ls -la ~/`` after an analysis
            summary is pure noise (the user explicitly complained).

        Keyword matching also uses word boundaries for short tokens
        (``git``, ``repo``, ``npm``, ``node``) so that a goal like
        "generate an analysis **report**" no longer matches "repo" and
        triggers an irrelevant home-directory listing.
        """
        # Skip entirely for non-code modes.
        if session_mode not in ("code", "coding"):
            return ""
        # Worker mode: the goal mentions hosts and containers as *data* (a
        # system review); running `docker ps` in the sandbox only appended
        # "docker: not found" to the answer, which then read as a finding.
        if getattr(config, "worker_mode", False):
            return ""

        import re as _re

        def _has_word(text: str, word: str) -> bool:
            """Substring match for multi-char tokens, word-boundary match
            for short ones where a substring match would produce false
            positives (repo → report, npm → nympo, node → anode).
            """
            if len(word) <= 4:
                return bool(_re.search(rf"\b{_re.escape(word)}\b", text))
            return word in text

        goal_lower = goal.lower()
        confirmation_cmds: List[Tuple[str, str]] = []

        if _has_word(goal_lower, "docker"):
            scoped_cmd = None
            for st in (subtasks or []):
                scoped_cmd = self._compose_scoped_ps_cmd(st.description or "")
                if scoped_cmd:
                    break
            if scoped_cmd:
                confirmation_cmds.append((_L(goal, "container_status"), scoped_cmd))
            else:
                confirmation_cmds.append((_L(goal, "docker_status"), "docker ps"))
        if any(_has_word(goal_lower, kw) for kw in ["clone", "git", "repository", "repo"]):
            # Use the effective workspace, not `~/` — listing the user's
            # whole home dir was leaking personal files into the summary.
            from config import effective_workspace_dir
            ws = effective_workspace_dir()
            confirmation_cmds.append(
                (_L(goal, "workspace_contents"), f"ls -la {ws!r} 2>/dev/null || ls -la .")
            )
        if any(_has_word(goal_lower, kw) for kw in ["install", "pip", "package"]):
            confirmation_cmds.append((_L(goal, "installed_pkgs"), "pip list 2>/dev/null | head -20"))
        if any(_has_word(goal_lower, kw) for kw in ["npm", "node", "yarn"]):
            confirmation_cmds.append((_L(goal, "node_packages"), "ls node_modules 2>/dev/null | head -10 || echo 'node_modules not found'"))

        if not confirmation_cmds:
            return ""

        output_parts: List[str] = [_L(goal, "confirmation_header")]
        for label, cmd in confirmation_cmds:
            try:
                proc = await asyncio.create_subprocess_shell(
                    cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(), timeout=15.0
                )
                out = stdout_b.decode(errors="replace").strip()
                err = stderr_b.decode(errors="replace").strip()
                result_text = (out or err or "(無輸出)")[:500]
                output_parts.append(f"\n**{label}**\n```\n{result_text}\n```")
            except Exception as exc:  # noqa: BLE001
                logger.debug("Confirmation check '%s' failed (non-fatal): %s", cmd, exc)

        return "\n".join(output_parts) if len(output_parts) > 1 else ""

    async def _orchestrator_complete(
        self, prompt: str, system: Optional[str] = None,
        task_id: str = "", task_description: str = "[orchestrator]",
    ) -> str:
        """Orchestrator-side text completion that respects llm_mode.

        Cloud mode → route to the same provider escalation uses, so the
        user truly doesn't need Ollama installed. Local / Mixed → keep
        the existing Gemma-via-Ollama path. On cloud failure (bad key,
        rate-limit, network blip) we fall back to Gemma so a transient
        cloud issue doesn't brick planning entirely — the user can see
        the warning in logs and fix it without losing the task.
        """
        from config import is_cloud_mode, orchestrator_on_cloud
        if not orchestrator_on_cloud():
            return await self._gemma_complete(
                prompt, system, task_id=task_id, task_description=task_description,
            )

        provider = self.escalation.provider
        # Mixed mode with a cloud orchestrator: the operator may pick a
        # different (faster / cheaper) model than the escalation model on
        # the same provider. Cloud mode keeps the provider's own model.
        model_override = None
        if not is_cloud_mode():
            model_override = (getattr(config, "orchestrator_cloud_model", "") or "").strip() or None
        import time as _time
        start = _time.monotonic()
        try:
            resp = await provider.complete_text(
                user_message=prompt,
                system=system or _PLAN_SYSTEM_BASE,
                max_tokens=int(getattr(config, "gemma_max_tokens", 4096) or 4096),
                model=model_override,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Cloud-mode orchestrator call failed (%s) — falling back to "
                "Gemma. Check Settings → Cloud LLM Provider key.", exc,
            )
            return await self._gemma_complete(
                prompt, system, task_id=task_id, task_description=task_description,
            )

        duration_ms = int((_time.monotonic() - start) * 1000)

        # Mirror the Gemma path's usage record so the Usage tab + cost
        # accounting still see this call. Best-effort: tracker failures
        # don't break planning.
        try:
            await self.tracker.record_usage(
                task_id=task_id,
                model=model_override or provider.model_name,
                model_provider=provider.provider_name,
                tokens_in=resp.usage.input_tokens,
                tokens_out=resp.usage.output_tokens,
                task_description=task_description,
                duration_ms=duration_ms,
            )
        except Exception:  # noqa: BLE001
            pass

        return resp.text

    async def _gemma_complete(
        self, prompt: str, system: Optional[str] = None,
        task_id: str = "", task_description: str = "[orchestrator]",
    ) -> str:
        # Stream if globally enabled — this is #3 (Streaming for
        # orchestrator). Without it the user stares at a blank "Working
        # on it… 0:14" for 5–15 s while Gemma plans the task. With it
        # enabled, JSON / reasoning text appears chunk-by-chunk so the
        # user immediately sees the agent is alive and thinking.
        stream_on = bool(getattr(config, "streaming_enabled", True))
        # Reach into the executor for its ws_callback so we don't have
        # to thread one separately into the orchestrator constructor.
        ws_emit = getattr(self.executor, "ws_callback", None) if stream_on else None

        payload = {
            "model":   config.gemma_model,
            "prompt":  prompt,
            "system":  system or _PLAN_SYSTEM_BASE,
            "stream":  stream_on,
            "options": {
                "temperature": float(getattr(config, "gemma_temperature", 0.1)),
                "num_predict": config.gemma_max_tokens,
                "num_ctx":     int(getattr(config, "gemma_num_ctx", 16384)),
            },
            # Same per-request keep_alive override the executor uses —
            # so orchestrator's plan + fast-chat / classifier calls all
            # benefit from the long retention setting without touching
            # Ollama's daemon config.
"keep_alive": getattr(config, "ollama_keep_alive", "24h"),
        }
        # Planning does not need a reasoning pass; on a 27B planner it was
        # minutes of hidden tokens. Switch applies to thinking families only.
        _th = local_engine.think_setting(config.gemma_model)
        if _th is not None:
            payload["think"] = _th
        import time as _time
        _t0 = _time.monotonic()
        try:
            if local_engine.routed(config.gemma_model):
                # The planner on a vLLM server of its own (vllm_models):
                # OpenAI chat, not streamed, so no plan.stream deltas.
                resp = await self._http.post(
                    local_engine.chat_endpoint(config.gemma_model),
                    json=local_engine.build_payload(
                        model=config.gemma_model,
                        messages=[{"role": "user", "content": prompt}],
                        system=system or _PLAN_SYSTEM_BASE, tools=None, stream=False,
                        temperature=float(getattr(config, "gemma_temperature", 0.1)),
                        num_predict=config.gemma_max_tokens,
                    ),
                )
                resp.raise_for_status()
                data = local_engine.normalize_response(resp.json())
                tokens_in    = data.get("prompt_eval_count", 0) or 0
                tokens_out   = data.get("eval_count", 0) or 0
                eval_dur_ns  = 0
                total_dur_ns = int((_time.monotonic() - _t0) * 1e9)
                response_text = (data.get("message") or {}).get("content") or ""
            elif stream_on:
                # /api/generate streams as NDJSON, each line:
                #   {"response": "...", "done": false}
                # final line carries done: true plus prompt/eval counts.
                acc = ""
                last: Dict[str, Any] = {}
                async with self._http.stream(
                    "POST",
                    f"{config.gemma_base_url}/api/generate",
                    json=payload,
                ) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line.strip():
                            continue
                        try:
                            chunk = json.loads(line)
                        except Exception:  # noqa: BLE001
                            continue
                        delta = chunk.get("response") or ""
                        if delta:
                            acc += delta
                            if ws_emit:
                                try:
                                    await ws_emit({
                                        "type":    "plan.stream.delta",
                                        "task_id": task_id,
                                        "text":    delta,
                                    })
                                except Exception:  # noqa: BLE001
                                    pass
                        if chunk.get("done"):
                            last = chunk
                # Mark stream end so the UI can switch from "planning…"
                # placeholder to the regular "Working on it…" timer.
                if ws_emit:
                    try:
                        await ws_emit({
                            "type":    "plan.stream.end",
                            "task_id": task_id,
                        })
                    except Exception:  # noqa: BLE001
                        pass
                tokens_in    = last.get("prompt_eval_count", 0) or 0
                tokens_out   = last.get("eval_count", 0) or 0
                eval_dur_ns  = last.get("eval_duration", 0) or 0
                total_dur_ns = last.get("total_duration", 0) or 0
                response_text = acc
                data = last
            else:
                resp = await self._http.post(
                    f"{config.gemma_base_url}/api/generate",
                    json=payload,
                )
                resp.raise_for_status()
                data = resp.json()
                tokens_in    = data.get("prompt_eval_count", 0) or 0
                tokens_out   = data.get("eval_count", 0) or 0
                eval_dur_ns  = data.get("eval_duration", 0) or 0
                total_dur_ns = data.get("total_duration", 0) or 0
                response_text = data.get("response", "")

            # ── Record Ollama usage (best-effort) ─────────────────────────────
            # #6 Auto-benchmark: include real wall-clock + measured t/s
            # so the Settings perf-stats query has data to aggregate.
            _t = local_engine.log_timing((task_description or "planner").split(" ")[0],
                                         config.gemma_model, data)
            if tokens_in or tokens_out:
                tps = (
                    tokens_out * 1_000_000_000 / eval_dur_ns
                    if eval_dur_ns > 0 and tokens_out > 0 else 0.0
                )
                try:
                    await self.tracker.record_usage(
                        task_id=task_id,
                        model=config.gemma_model,
                        model_provider="vllm" if local_engine.routed(config.gemma_model) else "ollama",
                        tokens_in=tokens_in,
                        tokens_out=tokens_out,
                        task_description=task_description,
                        duration_ms=int(total_dur_ns / 1_000_000),
                        tokens_per_sec=tps,
                        load_ms=_t["load_ms"],
                        prefill_ms=_t["prefill_ms"],
                    )
                except Exception:  # noqa: BLE001
                    pass

            # A successful call means the queue drained (the operator
            # restarted Ollama) — retries are allowed again.
            self._ollama_busy = False
            return response_text
        except Exception as exc:  # noqa: BLE001
            # httpx timeouts stringify to "" — keep the type, or the one
            # log line that explains a three-minute silence says nothing.
            self._last_gemma_error = f"{type(exc).__name__}: {exc}".rstrip(": ")
            # Ollama's queue-full 503 ("server busy, please try again.
            # maximum pending requests exceeded") is not transient: the
            # queue is full of requests that never drained (a model load
            # that hung), and every retry adds one more. Name the fix.
            _body = ""
            try:
                _body = (getattr(getattr(exc, "response", None), "text", "") or "")[:200]
            except Exception:  # noqa: BLE001
                pass
            if "pending requests exceeded" in _body or "server busy" in _body:
                self._last_gemma_error = (
                    "Ollama 佇列已滿（server busy — maximum pending requests "
                    "exceeded）。這不會自己好：請在伺服器執行 "
                    "`sudo systemctl restart ollama`，並確認規劃器模型載得進去"
                    "（`ollama ps`）。"
                )
                self._ollama_busy = True
            logger.error("Gemma call failed: %s (model=%s, stream=%s, endpoint=%s/api/generate)",
                         self._last_gemma_error, config.gemma_model, stream_on,
                         config.gemma_base_url)
            return "[]"

    @staticmethod
    def _parse_plan(raw: str, task_id: str, goal: str = "") -> List[SubTask]:
        """Parse Gemma's plan output into SubTask list.

        Tries multiple strategies to handle truncated or malformed JSON output:
        1. Direct JSON parse of the full response
        2. Slice from first '[' to last ']' (handles leading/trailing prose)
        3. Greedy regex match for a JSON array (handles code fences etc.)
        4. Extract individual JSON objects even from a truncated array
        5. Fallback: single subtask from the original goal so Qwen always runs
        """

        def _build_subtasks(items: list) -> List[SubTask]:
            subtasks: List[SubTask] = []
            for item in items[:10]:
                if not isinstance(item, dict):
                    continue
                desc = item.get("description", "").strip()
                if not desc:
                    continue
                subtasks.append(
                    SubTask(
                        parent_task_id=task_id,
                        description=desc,
                        skill_hint=item.get("skill_hint") or None,
                        agent=AgentRole.EXECUTOR,
                        order=int(item.get("order", len(subtasks))),
                    )
                )
            subtasks.sort(key=lambda s: s.order)
            return subtasks

        # ── Strategy 1: direct parse ─────────────────────────────────────────
        try:
            items = json.loads(raw.strip())
            if isinstance(items, list):
                result = _build_subtasks(items)
                if result:
                    return result
        except json.JSONDecodeError:
            pass

        # ── Strategy 2: first '[' … last ']' ────────────────────────────────
        start = raw.find("[")
        end   = raw.rfind("]")
        if start != -1 and end != -1 and end > start:
            try:
                items = json.loads(raw[start : end + 1])
                if isinstance(items, list):
                    result = _build_subtasks(items)
                    if result:
                        return result
            except json.JSONDecodeError:
                pass

        # ── Strategy 3: greedy regex (handles markdown fences) ───────────────
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if match:
            try:
                items = json.loads(match.group())
                if isinstance(items, list):
                    result = _build_subtasks(items)
                    if result:
                        return result
            except json.JSONDecodeError:
                pass

        # ── Strategy 4: extract individual objects from truncated array ───────
        obj_matches = re.findall(r'\{[^{}]*"description"[^{}]*\}', raw, re.DOTALL)
        if obj_matches:
            items = []
            for i, obj_str in enumerate(obj_matches):
                try:
                    obj = json.loads(obj_str)
                    if "order" not in obj:
                        obj["order"] = i
                    items.append(obj)
                except json.JSONDecodeError:
                    pass
            if items:
                result = _build_subtasks(items)
                if result:
                    logger.warning(
                        "Parsed %d subtasks from truncated JSON via object extraction.",
                        len(result),
                    )
                    return result

        # ── Strategy 5: fallback — at least let Qwen run something ───────────
        # The subtask description is passed verbatim into the executor's
        # user message. Earlier this was prefixed with "執行用戶的原始請求:"
        # which read to small chat-mode models as a verb instruction
        # ("execute the original request") and made them produce
        # past-tense action reports — e.g. user says "早安", executor
        # replies "已完成用戶的問候回應 / 已回覆用戶問候" instead of just
        # saying "早安！👋". Pass `goal` raw so the model treats it as
        # the actual question to answer.
        logger.warning(
            "Could not parse Gemma plan JSON (raw length=%d); "
            "falling back to single subtask from goal.",
            len(raw),
        )
        if goal:
            return [
                SubTask(
                    parent_task_id=task_id,
                    description=goal,
                    skill_hint=None,
                    agent=AgentRole.EXECUTOR,
                    order=0,
                )
            ]
        return []

    @staticmethod
    def _derive_status(subtasks: List[SubTask]) -> TaskStatus:
        statuses = {st.status for st in subtasks}
        if TaskStatus.FAILED in statuses:
            # Partial success needs at least one step that succeeded. Steps
            # left PENDING because earlier ones failed don't count: on
            # 2026-12-17 three failed steps + one never-run step came back
            # as "completed" and the CLI printed ✓ Done.
            if not statuses & {TaskStatus.COMPLETED, TaskStatus.ESCALATED}:
                return TaskStatus.FAILED
            return TaskStatus.COMPLETED  # partial success
        if TaskStatus.ESCALATED in statuses:
            return TaskStatus.COMPLETED
        return TaskStatus.COMPLETED
