# Mail Agent — AI 郵件分類與寄信核准助理

> 收到新信，AI 先辨識敏感內容，將需要人工處理的信留給你。  
> 回信時，先看收件人、主旨和完整草稿，再決定是否寄出。

[![觀看操作示範：收信觸發、整理信件、LINE 送審、核准寄出](docs/visuals/demo.gif)](docs/visuals/demo.mp4)

**[觀看完整演示影片（MP4，31 秒）](docs/visuals/demo.mp4)** · 模擬 LINE 畫面，使用虛構郵件與帳號，沒有連線到 Gmail、LINE，也沒有寄信。

流程：新信觸發判讀 → 整理結果推到 LINE、敏感信暫停 → 在 LINE 請助理回信，收到送審卡片 → 按「核准寄出」才寄出。送審卡片與回覆文字照 [送審卡片](apps/agent/agent/approvals/flex.py) 與 [LINE 對話](apps/agent/agent/core/line.py) 的實際格式。影片來源：[docs/visuals/src](docs/visuals/src)。

## 它能做什麼

| 功能 | 一句話說明 |
|---|---|
| 郵件分類 | 依信件內容辨識會議、待辦、求職通知等類別 |
| 敏感信暫停 | 命中敏感規則就暫停自動處理，使用者可在信箱處理後回來標記完成 |
| 對話查信 | 用自然語言搜尋指定範圍的信件，請助理擬回覆 |
| 寄信核准 | 在網頁或 LINE 檢查草稿，選擇核准或拒絕，並追蹤處理結果 |
| 記憶管理 | 查看助理提出的偏好與規則，決定哪些值得保留 |

## 關鍵數字

| 項目 | 結果 | 條件 |
|---|---|---|
| Python 測試 | **243 通過、0 失敗、74 跳過** | 公開版離線測試，未接正式服務 |
| 演示流程 | **2 個人工決策點** | 敏感信交由本人處理、對外寄信前核准 |

## 架構

```mermaid
flowchart LR
  A[新郵件] --> B{敏感內容檢查}
  B -->|命中| C[待手動處理]
  B -->|通過| D[模型分類]
  D --> E[郵件與分類紀錄]
  F[網頁或 LINE 對話] --> G[工具權限檢查]
  G -->|查信| E
  G -->|提出寄信請求| H{本人核准}
  H -->|同意| I[寄信工具]
  H -->|拒絕| J[結束並保留紀錄]
```

## 設計取捨

- 敏感內容採規則篩選，可能誤判或漏判。暫停清單只顯示識別碼，使用者回到原信箱查看內容。
- 將草稿與寄信分成兩個步驟。多一次確認，讓使用者能在寄出前檢查收件人與全文。

## 技術棧與專案結構

| 目錄 | 技術與用途 |
|---|---|
| [郵件模組](apps/agent/agent/modules/mail) | Python、郵件同步、分類與敏感內容檢查 |
| [核心服務](apps/agent/agent/core) | FastAPI、工具權限、記憶與核准狀態 |
| [資料層](apps/agent/agent/db) | PostgreSQL、pgvector、SQLAlchemy |
| [網頁介面](apps/web) | Next.js、React、TypeScript、Tailwind CSS |
| [測試](apps/agent/tests) | pytest，涵蓋郵件、對話與核准流程 |

## 快速開始（離線測試）

在沒有正式環境變數、憑證或個人設定的隔離環境使用 Python 3.12 與 uv。

```sh
cd apps/agent
uv sync --frozen
uv run --no-sync python -m pytest -q
```

需要資料庫或外部服務的測試可能跳過。請勿連接正式信箱或正式資料庫。

## 已知限制

此版本供程式碼審閱與測試。未附部署設定、n8n 流程、供應商回應樣本與維運資料。Hermes 查信網域使用 jobs.example.com。後端 API 依賴受信任的網路與前端驗證，請勿直接對外開放。

為防止夾帶私人檔案，Git 預設忽略所有新增檔案。新增原始碼時請逐檔審查後明確加入。發布前執行 `gitleaks git --redact --log-opts="--all" .`。
