"""敏感信件的規則篩選（決策 #37）：命中就只交給本地模型，信件不送雲端。

規則刻意寫寬，寧可多送本地。清單之後由對話修改（P6 程序記憶），現在是程式常數。
"""

from __future__ import annotations

import re
from email.utils import parseaddr

from agent.modules.mail.formatting import Email

# 寄件者網域（完全相同或是子網域）
SENSITIVE_DOMAINS = (
    "gov.tw", "gov",  # 政府機關：國稅局、健保署、戶政、監理…
    "nhi.gov.tw", "post.gov.tw",
    # 台灣主要銀行、證券、保險
    "ctbcbank.com", "cathaybk.com.tw", "cathayholdings.com", "esunbank.com.tw", "esunbank.com",
    "taishinbank.com.tw", "fubon.com", "megabank.com.tw", "firstbank.com.tw", "landbank.com.tw",
    "bot.com.tw", "tcb-bank.com.tw", "hncb.com.tw", "scsb.com.tw", "sinopac.com", "yuantabank.com.tw",
    "chb.com.tw", "kgibank.com", "dawho.tw", "richart.tw", "linebank.com.tw", "nextbank.com.tw",
    "rakuten-bank.com.tw", "standardchartered.com.tw", "citibank.com.tw", "hsbc.com.tw", "dbs.com.tw",
    "yuanta.com", "capital.com.tw", "kgi.com", "nanshan.com.tw", "cathaylife.com.tw", "fubonlife.com.tw",
    "shinkong.com.tw", "transglobe.com.tw",
)

# 寄件者顯示名稱或地址裡出現就算（機構類型）
SENDER_WORDS = ("銀行", "bank", "證券", "保險", "人壽", "醫院", "診所", "醫療", "國稅局", "健保", "戶政", "監理", "法院",
                "地檢署", "律師", "會計師")
# 含上面的字但不是那類機構（104／1111 人力銀行是求職網站，P3-6 評估發現被「銀行」誤判）
SENDER_EXCEPTIONS = ("人力銀行",)

# 主旨或本文出現就算（文件或資料類型）
CONTENT_WORDS = (
    "密碼", "驗證碼", "一次性密碼", "otp", "password", "verification code", "passcode",
    "身分證", "身份證", "護照", "居留證", "健保卡",
    "病歷", "診斷", "檢驗報告", "檢查報告", "處方", "掛號", "門診", "住院", "medical", "diagnosis", "prescription",
    "薪資", "薪水", "薪轉", "扣繳憑單", "所得稅", "報稅", "綜所稅", "稅單", "payslip", "payroll", "tax return",
    "對帳單", "帳戶明細", "交易明細", "存款", "貸款", "房貸", "信貸", "保單", "理賠", "繳款單",
    "bank statement", "account statement",
    "勞保", "勞退", "退休金", "存證信函", "訴訟", "傳票",
)


def _domain_matches(domain: str) -> str | None:
    for d in SENSITIVE_DOMAINS:
        if domain == d or domain.endswith("." + d):
            return d
    return None


def sensitive_reason(email: Email) -> str | None:
    """命中規則就回原因（寫進 classifications.sensitive_reason），否則回 None。"""
    sender = email.headers.get("from", "")
    name, address = parseaddr(sender)
    domain = address.rpartition("@")[2].lower()
    if domain and (d := _domain_matches(domain)):
        return f"寄件網域 {d}"
    lowered_sender = f"{name} {address}".lower()
    for phrase in SENDER_EXCEPTIONS:
        lowered_sender = lowered_sender.replace(phrase, "")
    for word in SENDER_WORDS:
        if _SENDER[word].search(lowered_sender):
            return f"寄件者含「{word}」"
    text = f"{email.headers.get('subject', '')}\n{email.body}".lower()
    for word in CONTENT_WORDS:
        if _CONTENT[word].search(text):
            return f"內容含「{word}」"
    return None


def sensitive_text_reason(text: str, *, senders: bool = True) -> str | None:
    """檢查要交給雲端模型的完整上下文，包含舊訊息和工具結果。

    senders=False 不找銀行、保險這類寄件者字眼：寄件者已經另外確認過（例如確定是 104 寄的），
    文字裡的「國泰世紀產物保險」只是應徵的公司名（#140）。"""
    lowered = text.lower()
    for address in re.findall(r"[\w.+-]+@([a-z0-9.-]+)", lowered):
        if domain := _domain_matches(address):
            return f"寄件網域 {domain}"
    for word in CONTENT_WORDS:
        if _CONTENT[word].search(lowered):
            return f"內容含「{word}」"
    if not senders:
        return None
    sender_text = lowered
    for phrase in SENDER_EXCEPTIONS:
        sender_text = sender_text.replace(phrase, "")
    for word in SENDER_WORDS:
        if _SENDER[word].search(sender_text):
            return f"寄件者含「{word}」"
    return None


def _pattern(word: str) -> re.Pattern[str]:
    # 英文字要整個字相符（otp 不能命中 footprint、bank 不能命中 jobbank）；中文沒有字界，直接找子字串
    escaped = re.escape(word.lower())
    return re.compile(rf"\b{escaped}\b" if word.isascii() else escaped)


_CONTENT = {word: _pattern(word) for word in CONTENT_WORDS}
_SENDER = {word: _pattern(word) for word in SENDER_WORDS}  # bank 不能命中 jobbank@jobs.example.com
