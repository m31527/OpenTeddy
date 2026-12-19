<div align="center">

<sub><a href="README.md">English</a> | 繁體中文</sub>

<img src="static/android-chrome-512x512.png" alt="OpenTeddy 吉祥物" width="140" />

# OpenTeddy

**你的 AI，你的電腦，你的技能。**

開源、本地優先的 AI agent，用來完成真正的工作、把重複的事自動化。<br/>
用 Ollama 在本機執行；困難的步驟可選擇交給雲端模型；重複的工作流程會變成 Python 技能。

[官網](https://openteddy.net/) · [下載](https://github.com/m31527/OpenTeddy/releases/latest) · [快速開始](#快速開始) · [文件](docs/README.md) · [完整說明](README.zh-TW.full.md) · [English](README.md)

[![GitHub stars](https://img.shields.io/github/stars/m31527/OpenTeddy?style=social)](https://github.com/m31527/OpenTeddy/stargazers)
[![Latest release](https://img.shields.io/github/v/release/m31527/OpenTeddy)](https://github.com/m31527/OpenTeddy/releases/latest)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-local-black?logo=ollama&logoColor=white)

</div>

---

OpenTeddy 不是聊天視窗。你給它一個目標——「分析這個 CSV，給我一份有圖表的
HTML 報告」——它會拆解步驟、呼叫工具（shell、檔案、Python、網頁、資料庫、你的
瀏覽器）、檢查產出的檔案是不是真的符合要求，再把結果交給你。

<p align="center">
  <img src="docs/media/demo-local-data-analysis.gif" alt="OpenTeddy 儀表板：附上 CSV，agent 在本機規劃並執行分析，回傳附圖表的 HTML 報告" width="820" />
  <br/>
  <sub>真實操作，只用本機模型（DGX Spark 上的 qwen3.6:35b + gemma4:e4b）：附上 CSV、要一份報告，約 30 秒拿到回答和附圖表的 HTML 報告。畫面中的請求是英文。</sub>
</p>

## 為什麼選 OpenTeddy？

- **本地優先。** 規劃與執行透過 Ollama 在你自己的硬體上跑。標記為「僅本地」的
  session 不會呼叫任何雲端 API。
- **可選的雲端後援。** 混合模式下，本地真的做不完的步驟（逾時、重複失敗、信心過低）
  可以交給你設定的雲端供應商：Anthropic、OpenAI、Gemini、Deepseek 或 OpenRouter。
  沒有加金鑰就不會升級。
- **自我成長的技能。** 重複做類似的事時，OpenTeddy 會察覺這個模式、（在混合模式下）
  產生一個純 Python 技能、測試它，並從 `TESTING` 升級為 `ACTIVE`。ACTIVE 技能
  執行時不經過規劃器。
- **一個 runtime，多個入口。** 網頁儀表板、`openteddy` CLI、有 SSE 進度的 REST
  Task API、排程、Telegram，以及給 Claude Code 用的 MCP server，都進到同一個
  agent 核心。

## 能做什麼？

| 你想要… | OpenTeddy 會… |
|---|---|
| **把資料變成報告** | 讀 CSV / Excel / PDF / Word / PowerPoint，用 `python_exec` 跑 pandas，產出含 Chart.js 圖表的 HTML 報告。 |
| **完成小型程式工作** | 在每個 session 自己的工作區寫檔、跑測試、引用測試結果。高風險 shell 指令會等你核准。 |
| **自動操作瀏覽器** | 透過 OpenTeddy 擴充功能在你自己的 Chrome 裡工作，或在伺服器上用 headless Chrome，讀頁面、整理資訊。 |
| **定時執行** | 「每天早上 8 點整理…」——綁定 session 的 cron 排程，可設定「有事才通知」，並有每日摘要。 |
| **隨處使用** | Telegram bot、透過 Tailscale 用手機瀏覽器、任何程式 `POST /tasks`，或在 Claude Code 裡用 `openteddy mcp`。 |
| **在上面開發** | 有工具範圍（`allowed_tools`）的 Agent、綁定的資料庫，以及不會進入提示詞的 API 憑證。 |

每一項的詳細說明都在[完整說明](README.zh-TW.full.md)（更細的技術細節見[英文完整版](README.full.md)）。

## 快速開始

**需求：** macOS、Linux，或 Windows 上的 WSL2 · Python 3.10+ · git ·
[Ollama](https://ollama.com)（建議）· 要做實際工作需 16 GB 以上記憶體。
不需要雲端金鑰。安裝程式會依記憶體挑模型並下載：

| 記憶體 | 規劃 / 執行模型 | 下載量 |
|---|---|---|
| 64 GB 以上 | `gemma4:e4b` / `qwen4:35b-a3b` | 約 44 GB |
| 48–63 GB | `gemma4:e4b` / `qwen3.6:35b` | 約 30 GB |
| 16–47 GB | `gemma4:e4b` / `qwen3.5:9b` | 約 14 GB |
| 16 GB 以下 | `gemma4:e2b` / `qwen3.5:2b` | 約 8 GB，只適合聊天和短文字 |

硬碟空間不夠會自動降一級。可用 `GEMMA_MODEL` / `QWEN_MODEL` 指定，或加
`--small-models`。[各級測試結果](benchmarks/results/2026-12-18-model-tiers/README.md)。

### 1. 安裝

先下載安裝程式、看過內容，再執行：

```bash
curl -fsSL https://openteddy.net/install -o /tmp/openteddy-install.sh
less /tmp/openteddy-install.sh            # 可選：加 --dry-run 只顯示會做什麼
bash /tmp/openteddy-install.sh
```

或一行完成：`curl -fsSL https://openteddy.net/install | bash`。
安裝程式會把 repo clone 到 `~/OpenTeddy`、建立 `.venv`、安裝 `requirements.txt`，
有 Ollama 時會拉預設模型；不使用 `sudo`。想手動安裝？見
[手動安裝](README.full.md#quick-start-manual)。

### 2. 啟動 runtime

```bash
cd ~/OpenTeddy
./run.sh --open          # 儀表板在 http://localhost:8000（會佔住這個終端機）
```

### 3. 交給它一個真的任務

開**第二個終端機**：

```bash
cd ~/OpenTeddy
./openteddy run --local-only "分析 ~/OpenTeddy/examples/sales_sample.csv：每月營收趨勢、前三名產品、一張圖表，存成 HTML"
```

終端機會顯示計畫、每次工具呼叫與結果。需要核准的步驟（寫入檔案、安裝套件）
會詢問 `approve? [y/N]`。報告存在 `agent-workspace/` 下該任務的 session
資料夾，也會出現在儀表板上。`examples/sales_sample.csv` 隨 repo 附上。也可以
把同一句話貼進儀表板。

**該用哪個模型？** 這個任務（英文版 README 的英文指令）每組模型只用本機跑 5 次，
規劃都用 `gemma4:e4b`：`qwen4:35b-a3b` 5/5（中位數 67 秒）、`qwen3.6:35b` 5/5
（134 秒）、`qwen3.5:9b` 5/5（289 秒）；2B 組合 0/4。
[細節](benchmarks/results/2026-12-18-model-tiers/README.md)。之後要換模型，先
`ollama pull`，再到 **設定 → 模型設定** 選規劃模型與執行模型。

用 `./stop.sh` 停止伺服器。更多指令：[docs/cli.md](docs/cli.md)。

### 桌面 App（macOS，Apple Silicon）

每個 [Release](https://github.com/m31527/OpenTeddy/releases/latest) 都附有已簽章、
已公證的 `.dmg`。引導精靈會幫你安裝 Ollama，並依硬體拉合適的模型。

## 本地、混合與雲端模式

| 模式 | 需要什麼 | 哪些東西會離開你的機器 |
|---|---|---|
| **僅本地** | Ollama。設定 `OPENTEDDY_LLM_MODE=local` 或 Settings →「Local only」，或把單一 session 設為僅本地。 | 不會有模型呼叫送到雲端 LLM。 |
| **混合**（預設） | 一把雲端金鑰，貼在 Settings → Cloud LLM Provider。 | 只有本地失敗後升級的步驟，以及技能生成的提示。僅本地的 session 仍不會送任何東西給雲端 LLM。 |
| **全雲端** | 一把雲端金鑰。 | 每個步驟都交給雲端供應商，不需要 Ollama。 |

「本地」指的是**模型呼叫**。你要求的工具仍會用到網路：網頁搜尋、抓網頁、Telegram、
Google 行事曆／Gmail、Home Assistant、Agent 呼叫的 API 等。技能的**生成**需要雲端
金鑰；個別技能也可能呼叫外部服務。

## 運作方式

```mermaid
flowchart LR
    U["網頁 · CLI · Telegram · 排程 · Task API · MCP"] --> K["OpenTeddy runtime<br/>規劃 → 執行 → 驗收"]
    K --> L["Ollama 本地模型<br/>（規劃器 + 執行器）"]
    K --> T["工具<br/>shell · 檔案 · python · 網頁 · 資料庫 · 瀏覽器"]
    K --> S["ACTIVE Python 技能"]
    K -. "僅混合模式：本地硬失敗" .-> C["你設定的雲端 LLM"]
    C -. "僅混合模式：生成技能" .-> S
    T --> A["報告、檔案、答案"]
    S --> A
```

虛線在僅本地的 session 中永遠不會發生。規劃器把目標拆成子任務；執行器用
function calling 完成每一步；產出檢查會讀取檔案，不符合目標就要求重做。
細節見英文完整版：[架構](README.full.md#architecture)、
[Loop hardening](README.full.md#loop-hardening-small-model-resilience)、
[自我成長機制](README.full.md#self-growth-mechanism)、
[安全模型](README.full.md#security-model)。

## 安全預設

- 預設只綁定 `127.0.0.1`；`--host 0.0.0.0` 需要明確開啟。
- 高風險 shell 指令（`rm`、`sudo`、`mv`…）會暫停等你核准；所有資料庫路徑都封鎖破壞性 SQL。
- 每個 session 有自己的工作資料夾。
- Agent 可以限制工具範圍；憑證在伺服器端代入，且只送往允許的主機。

這是會在你電腦上執行指令的 agent。開放到網路或無人值守執行前，請先讀
[安全模型](README.full.md#security-model)。回報安全漏洞請見 [SECURITY.md](SECURITY.md)。

## 模型與平台

| 平台 | 狀態 |
|---|---|
| macOS，Apple Silicon | ✅ 桌面版 `.dmg`（已簽章＋公證）與原始碼安裝。主要開發平台。 |
| Linux x86_64 / arm64（含 NVIDIA DGX Spark） | ✅ 原始碼安裝、網頁儀表板、可選常駐服務。桌面 App：v1.1.8 起在[發布頁](https://github.com/m31527/OpenTeddy/releases/latest)提供 x86_64 AppImage 與 `.deb`（新上架；沒有 arm64 版）。 |
| Windows | ✅ 透過 WSL2（建議）。⚠️ 原生 Windows 僅部分支援——agent 產生的是 POSIX shell 指令。 |
| Docker | ✅ `docker compose up -d`——預設容器看不到主機上的檔案，見 [Docker](README.full.md#docker-deployment)。 |

安裝程式會依機器挑模型（見快速開始的表）；16 GB 以下會用 `gemma4:e2b` +
`qwen3.5:2b`，能聊天但做不了實際工作。更多選擇見[建議模型](README.full.md#recommended-models-capable-hardware)
與可選的 [vLLM 後端](docs/vllm-deployment.md)（Linux + NVIDIA）。

## 文件

| | |
|---|---|
| [文件索引](docs/README.md) | 所有指南一覽 |
| [繁中完整說明](README.zh-TW.full.md) · [英文完整版](README.full.md) | 原本完整的 README：安裝、設定、所有功能 |
| [CLI](docs/cli.md) | `openteddy run`、任務、技能、Agent、排程、服務 |
| [API](docs/api.md) | Task API、SSE 事件、OpenAI 相容的 `/v1` 端點 |
| [Roadmap](docs/agent-roadmap.md) | 已完成、規劃中與實驗中的項目 |
| [Benchmarks](benchmarks/README.md) | 如何量測本地、混合與技能重用 |

## 參與貢獻

歡迎回報 bug、讓你困惑的模型設定，或分享你做的技能。請先看
[CONTRIBUTING.md](CONTRIBUTING.md) 與 [issue 範本](https://github.com/m31527/OpenTeddy/issues/new/choose)。

如果 OpenTeddy 幫你在本機跑出有用的 AI 工作流程，給個 ⭐ 能讓更多人發現它。

## 授權

OpenTeddy 的開源核心以 MIT 授權釋出。隨附的第三方內容保留各自的授權，見
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。付費桌面版與進階技能包另有授權
（見[桌面版說明](README.full.md#desktop-client-macos)）。
