# Mail Agent

郵件助理的原始碼與離線測試。Python 核心負責分類、敏感內容篩選、工具權限與寄信核准。Next.js 前端提供對話、記憶及核准介面。

## 離線測試

在沒有正式環境變數、憑證或個人設定的隔離環境使用 Python 3.12 與 uv。

```sh
cd apps/agent
uv sync --frozen
uv run --no-sync python -m pytest -q
```

需要資料庫或外部服務的測試可能跳過。請勿連接正式信箱或正式資料庫。

## 適用範圍

此版本供程式碼審閱與測試。未附部署設定、n8n 流程、供應商回應樣本與維運資料。Hermes 查信網域使用 jobs.example.com。後端 API 依賴受信任的網路與前端驗證，請勿直接對外開放。

為防止夾帶私人檔案，Git 預設忽略所有新增檔案。新增原始碼時請逐檔審查後明確加入。發布前執行 `gitleaks git --redact --log-opts="--all" .`。
