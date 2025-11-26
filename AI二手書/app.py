# app.py — 大學生二手書交易平台（分頁版）
# 功能：
#  - 上傳封面 → AI 自動判斷書名/科目/估價/ESG → 上架
#  - 賣家中心：智慧分析 / 互動回饋 / 賣家成長 / 綠色交易履歷
#  - 我的賣場：看到自己的上架書籍，含封面、編輯、刪除
#
# 需要套件：
#   pip install streamlit requests pandas numpy scikit-learn easyocr pillow torch torchvision torchaudio

import os, io, re, json, base64, time, hashlib, uuid
from datetime import datetime
from typing import List, Dict, Any, Optional

import streamlit as st
import pandas as pd
import numpy as np
import requests

# ====== 可選 OCR（沒裝會自動略過） ======
OCR_AVAILABLE = False
try:
    import easyocr
    from PIL import Image
    _reader = easyocr.Reader(['ch_tra', 'ch_sim', 'en'])
    OCR_AVAILABLE = True
except Exception:
    pass

# ================= 基本設定 =================
APP_TITLE = "📚 大學生二手書交易平台"
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:1b")
OLLAMA_URL   = os.getenv("OLLAMA_URL",   "http://localhost:11434/api/chat")

SELLER_ID = os.getenv("SELLER_ID", "seller_demo_0001")  # 表面顯示「已驗證」用

GH_TOKEN  = os.getenv("GH_TOKEN")
GH_REPO   = os.getenv("GH_REPO")
GH_BRANCH = os.getenv("GH_BRANCH", "main")
DATA_DIR  = os.getenv("DATA_DIR", "data")

# ESG 與預設設定
BASELINE_LAST_MILE_KM = float(os.getenv("BASELINE_LAST_MILE_KM", "8"))
MEETUP_KM             = float(os.getenv("MEETUP_KM", "2"))
EMIT_TRUCK_KG_PER_KM  = float(os.getenv("EMIT_TRUCK_KG_PER_KM", "0.20"))
EMIT_WALK_BIKE_PER_KM = 0.0
DEFAULT_CONDITION = os.getenv("DEFAULT_CONDITION", "A")
TEMPERATURE       = float(os.getenv("LLM_TEMPERATURE", "0.6"))

SUBJECTS = [
    "經濟/財管/會計","管理/行銷/策略","統計/資料科學","資工/程式",
    "語言/文學","社科/心理/教育","法律/政治","醫護/生科","藝術/設計","其他"
]

ISBN_RE = re.compile(r"(97[89]\d{10}|\d{9}[\dxX])")

# ---------------- GitHub helper（可選） ----------------
def _gh_headers():
    return {"Authorization": f"token {GH_TOKEN}"} if GH_TOKEN else {}

def gh_read_csv(path_in_repo: str) -> Optional[pd.DataFrame]:
    if not (GH_TOKEN and GH_REPO):
        return None
    url = f"https://api.github.com/repos/{GH_REPO}/contents/{path_in_repo}?ref={GH_BRANCH}"
    try:
        r = requests.get(url, headers=_gh_headers(), timeout=25)
        if r.status_code == 200:
            content = r.json()["content"]
            csv_bytes = base64.b64decode(content)
            return pd.read_csv(io.BytesIO(csv_bytes))
    except Exception:
        return None
    return None

def gh_write_csv(path_in_repo: str, df: pd.DataFrame, message: str = "update", sha: Optional[str]=None):
    if not (GH_TOKEN and GH_REPO):
        return False
    url_get = f"https://api.github.com/repos/{GH_REPO}/contents/{path_in_repo}?ref={GH_BRANCH}"
    url_put = f"https://api.github.com/repos/{GH_REPO}/contents/{path_in_repo}"
    try:
        cur_sha = sha
        if cur_sha is None:
            g = requests.get(url_get, headers=_gh_headers(), timeout=20)
            if g.status_code == 200:
                cur_sha = g.json().get("sha")
        b = io.BytesIO()
        df.to_csv(b, index=False, encoding="utf-8-sig")
        data = {
            "message": message,
            "content": base64.b64encode(b.getvalue()).decode("utf-8"),
            "branch": GH_BRANCH,
        }
        if cur_sha:
            data["sha"] = cur_sha
        p = requests.put(url_put, headers=_gh_headers(), json=data, timeout=25)
        return p.status_code in (200, 201)
    except Exception:
        return False

# ---------------- 本地 CSV helper ----------------
def ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)

def local_read_csv(path_local: str, seed_rows=None, cols=None) -> pd.DataFrame:
    ensure_data_dir()
    fp = os.path.join(DATA_DIR, path_local)
    if os.path.exists(fp):
        return pd.read_csv(fp)
    df = pd.DataFrame(seed_rows or [], columns=cols)
    df.to_csv(fp, index=False, encoding="utf-8-sig")
    return df

def local_write_csv(path_local: str, df: pd.DataFrame):
    ensure_data_dir()
    fp = os.path.join(DATA_DIR, path_local)
    df.to_csv(fp, index=False, encoding="utf-8-sig")

# ---------------- 後台資料載入（含修復舊資料） ----------------
def load_backend_tables():
    # 種子資料（第一次沒有 CSV 時用）
    seed_hist = [
        ["個體經濟學","經濟/財管/會計","A",350],
        ["行銷管理","管理/行銷/策略","A",320],
        ["統計學導論","統計/資料科學","B",260],
        ["Python 程式設計","資工/程式","A",420],
    ]
    cols_hist = ["title","subject","condition","price"]

    seed_inv = [
        ["Python 程式設計入門","資工/程式","A","含範例與練習","9789863471234","book_"+uuid.uuid4().hex[:12]],
        ["行銷管理（Kotler）","管理/行銷/策略","A","附重點筆記","9789863123456","book_"+uuid.uuid4().hex[:12]],
    ]
    cols_inv = ["title","subject","condition","desc","isbn","book_id"]

    seed_tx = []
    cols_tx = ["time","buyer","seller","title","price","rating","saved_kg","scam","tx_id","book_id"]

    seed_views = []  # book_id, views, last_view_time
    cols_views = ["book_id","views","last_view_time"]

    seed_seller = [[SELLER_ID, "未命名書店", 1, "", 0, 0.0]]
    cols_seller = ["seller_id","nickname","level","badge","total_sales","total_esg"]

    # 先試 GitHub
    hist = gh_read_csv("history.csv") if GH_TOKEN and GH_REPO else None
    inv  = gh_read_csv("inventory.csv") if GH_TOKEN and GH_REPO else None
    tx   = gh_read_csv("transactions.csv") if GH_TOKEN and GH_REPO else None
    views= gh_read_csv("views.csv") if GH_TOKEN and GH_REPO else None
    seller = gh_read_csv("seller.csv") if GH_TOKEN and GH_REPO else None

    # 否則用本地 + seed
    if hist is None:
        hist = local_read_csv("history.csv", seed_rows=seed_hist, cols=cols_hist)
    if inv is None:
        inv = local_read_csv("inventory.csv", seed_rows=seed_inv, cols=cols_inv)
    if tx is None:
        tx = local_read_csv("transactions.csv", seed_rows=seed_tx, cols=cols_tx)
    if views is None:
        views = local_read_csv("views.csv", seed_rows=seed_views, cols=cols_views)
    if seller is None:
        seller = local_read_csv("seller.csv", seed_rows=seed_seller, cols=cols_seller)

    # ---- 修復欄位缺失：inventory ----
    for col in ["title","subject","condition","desc","isbn","book_id"]:
        if col not in inv.columns:
            inv[col] = "" if col != "book_id" else None
    # book_id 空的補上
    for i in inv.index:
        if not str(inv.at[i, "book_id"]) or str(inv.at[i, "book_id"]) == "nan":
            inv.at[i, "book_id"] = "book_" + uuid.uuid4().hex[:12]

    # ---- 修復欄位缺失：transactions ----
    for col in ["time","buyer","seller","title","price","rating","saved_kg","scam","tx_id","book_id"]:
        if col not in tx.columns:
            if col == "price":
                tx[col] = 0
            elif col == "saved_kg":
                tx[col] = 0.0
            else:
                tx[col] = ""

    # 如果某些交易沒有 book_id，就嘗試用 title 對應 inventory
    for i in tx.index:
        if not str(tx.at[i, "book_id"]) or str(tx.at[i, "book_id"]) == "nan":
            title = str(tx.at[i, "title"])
            match = inv[inv["title"] == title]
            if not match.empty:
                tx.at[i, "book_id"] = match.iloc[0]["book_id"]
            else:
                tx.at[i, "book_id"] = "book_" + uuid.uuid4().hex[:12]

    # ---- 修復欄位缺失：views ----
    for col in ["book_id","views","last_view_time"]:
        if col not in views.columns:
            if col == "views":
                views[col] = 0
            else:
                views[col] = ""

    # ---- 修復欄位缺失：seller ----
    for col in ["seller_id","nickname","level","badge","total_sales","total_esg"]:
        if col not in seller.columns:
            if col in ["level","total_sales"]:
                seller[col] = 0
            elif col == "total_esg":
                seller[col] = 0.0
            else:
                seller[col] = ""
    # 確保目前 SELLER_ID 一定存在
    if SELLER_ID not in seller["seller_id"].astype(str).tolist():
        seller = pd.concat(
            [seller, pd.DataFrame([{
                "seller_id": SELLER_ID,
                "nickname": "未命名書店",
                "level": 1,
                "badge": "",
                "total_sales": 0,
                "total_esg": 0.0
            }])],
            ignore_index=True
        )

    return hist, inv, tx, views, seller

def save_inventory(inv: pd.DataFrame):
    ok = False
    if GH_TOKEN and GH_REPO:
        ok = gh_write_csv("inventory.csv", inv, message="update inventory")
    if not ok:
        local_write_csv("inventory.csv", inv)

def save_transactions(tx: pd.DataFrame):
    ok = False
    if GH_TOKEN and GH_REPO:
        ok = gh_write_csv("transactions.csv", tx, message="update transactions")
    if not ok:
        local_write_csv("transactions.csv", tx)

def save_views(views: pd.DataFrame):
    ok = False
    if GH_TOKEN and GH_REPO:
        ok = gh_write_csv("views.csv", views, message="update views")
    if not ok:
        local_write_csv("views.csv", views)

def save_seller(seller: pd.DataFrame):
    ok = False
    if GH_TOKEN and GH_REPO:
        ok = gh_write_csv("seller.csv", seller, message="update seller")
    if not ok:
        local_write_csv("seller.csv", seller)

# ---------------- LLM / OCR / 基本邏輯 ----------------
def call_ollama_chat(messages: List[Dict[str,str]], model=OLLAMA_MODEL, temperature=TEMPERATURE) -> str:
    try:
        resp = requests.post(
            OLLAMA_URL,
            json={
                "model": model,
                "messages": messages,
                "options": {"temperature": temperature},
                "stream": False,
            },
            timeout=120,
        )
        resp.raise_for_status()
        data = resp.json()
        return data.get("message", {}).get("content", "").strip()
    except Exception as e:
        return f"❌ Ollama 錯誤：{e}"

def ocr_text(image_bytes: bytes) -> str:
    if not OCR_AVAILABLE:
        return ""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    result = _reader.readtext(np.array(img), detail=0, paragraph=True)
    return " ".join(result)

def parse_isbn(text: str) -> str:
    m = ISBN_RE.search(text.replace("-", "").replace(" ", ""))
    return m.group(1) if m else ""

def classify_title_subject_with_llm(ocr_snippets: str) -> Dict[str,str]:
    sys_msg = "你是圖書分類員，負責從雜訊文字中擷取中文書名與科目。科目僅能為：" + "、".join(SUBJECTS)
    usr = f"""以下是 OCR 擷取到的文字片段（可能有雜訊與英文）：
{ocr_snippets}

請輸出 JSON：{{"title":"書名(若不確定就猜一個合理稱呼)","subject":"從清單中擇一"}}，不加註解。"""
    out = call_ollama_chat(
        [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": usr},
        ]
    )
    try:
        j = json.loads(out)
        title = (j.get("title") or "").strip() or "未命名書籍"
        subject = j.get("subject") if j.get("subject") in SUBJECTS else "其他"
        return {"title": title, "subject": subject}
    except Exception:
        cn = re.findall(r"[\u4e00-\u9fa5A-Za-z0-9（）()：:\-\s]{4,}", ocr_snippets or "")
        title = sorted(cn, key=len, reverse=True)[0].strip() if cn else "未命名書籍"
        return {"title": title, "subject": "其他"}

def suggest_price_range(hist: pd.DataFrame, subject: str, condition: str, ocr_text: str = "") -> Dict[str,Any]:
    """
    改良版 AI 估價：
    - 以科目中位數為基準
    - 品況 S/A/B/C
    - OCR 內容判斷版本、筆記、破損等
    """
    if subject in hist["subject"].unique():
        base = float(hist[hist["subject"] == subject]["price"].median())
    else:
        base = float(hist["price"].median())
    if np.isnan(base) or base <= 0:
        base = 300  # 防呆

    cond_factor = {"S": 1.20, "A": 1.00, "B": 0.85, "C": 0.70}.get(condition, 1.0)
    price = base * cond_factor

    text = ocr_text.lower()
    if "第" in text and "版" in text:
        price += 40
    if any(k in text for k in ["重點", "完全", "精華"]):
        price += 20
    if any(k in text for k in ["破損", "舊"]):
        price -= 30
    if "筆記" in text:
        price -= 10

    price = max(30, price)
    lo, hi = price * 0.9, price * 1.15

    return {
        "base": round(base),
        "suggested": round(price),
        "range": (round(lo), round(hi)),
        "cond": condition,
    }

def estimate_esg_saving() -> float:
    baseline = BASELINE_LAST_MILE_KM * EMIT_TRUCK_KG_PER_KM
    meetup   = MEETUP_KM * EMIT_WALK_BIKE_PER_KM
    return max(0.0, round(baseline - meetup, 3))

def heuristic_risk_flags(suggested_price: float, base_median: float) -> str:
    if suggested_price < 0.5 * base_median:
        return "⚠️ 異常低價（疑似釣魚/騙標）"
    return "✓ 正常範圍"

# ---------------- 瀏覽紀錄 / 賣家更新 / 智慧分析 ----------------
def init_book_view(views_df: pd.DataFrame, book_id: str):
    if book_id in views_df["book_id"].astype(str).tolist():
        return views_df
    new = pd.DataFrame([{"book_id": book_id, "views": 0, "last_view_time": ""}])
    views_df = pd.concat([views_df, new], ignore_index=True)
    return views_df

def record_view(views_df: pd.DataFrame, book_id: str):
    if book_id not in views_df["book_id"].astype(str).tolist():
        views_df = init_book_view(views_df, book_id)
    idxs = views_df.index[views_df["book_id"] == book_id].tolist()
    if idxs:
        idx = idxs[0]
        views_df.at[idx, "views"] = int(views_df.at[idx, "views"]) + 1
        views_df.at[idx, "last_view_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    return views_df

def update_seller_after_sale(seller_df: pd.DataFrame, seller_id: str, saved_kg: float):
    if seller_id not in seller_df["seller_id"].astype(str).tolist():
        new = {"seller_id": seller_id, "nickname": "未命名商店", "level": 1,
               "badge": "", "total_sales": 0, "total_esg": 0.0}
        seller_df = pd.concat([seller_df, pd.DataFrame([new])], ignore_index=True)
    idx = seller_df.index[seller_df["seller_id"] == seller_id][0]
    seller_df.at[idx, "total_sales"] = int(seller_df.at[idx, "total_sales"]) + 1
    seller_df.at[idx, "total_esg"] = float(seller_df.at[idx, "total_esg"]) + float(saved_kg)

    sales = int(seller_df.at[idx, "total_sales"])
    if sales >= 100:
        level = 5
    elif sales >= 31:
        level = 4
    elif sales >= 11:
        level = 3
    elif sales >= 4:
        level = 2
    else:
        level = 1
    seller_df.at[idx, "level"] = level

    esg = float(seller_df.at[idx, "total_esg"])
    if esg > 100:
        badge = "🌳 綠色英雄"
    elif esg > 20:
        badge = "🌿 永續達人"
    elif esg > 2:
        badge = "🌱 ESG 新手"
    else:
        badge = ""
    seller_df.at[idx, "badge"] = badge
    return seller_df

def analyze_seller_behavior(seller_id: str, tx_df: pd.DataFrame,
                            inv_df: pd.DataFrame, views_df: pd.DataFrame) -> Dict[str,Any]:
    out = {"summary": [], "suggestions": []}
    my_inv = inv_df
    counts = len(my_inv)
    out["summary"].append(f"上架數量：{counts} 本")

    median_market = float(tx_df["price"].median()) if (not tx_df.empty and "price" in tx_df.columns) else 0
    out["summary"].append(f"市場價格中位數（參考交易）：{median_market:.0f} 元")

    desc_len = my_inv["desc"].fillna("").apply(len).mean() if not my_inv.empty else 0
    out["summary"].append(f"平均描述字數：{desc_len:.0f}")

    total_views = views_df[views_df["book_id"].isin(my_inv.get("book_id", []))]["views"].sum() if not views_df.empty else 0
    out["summary"].append(f"累積曝光次數（估）：{int(total_views)}")

    if desc_len < 30:
        out["suggestions"].append("描述偏短：建議補充 50–150 字的內容（章節、使用狀況、是否有筆記）。")
    if counts < 3:
        out["suggestions"].append("上架數量少：一次上架多本同科書可增加曝光。")
    if total_views < 10:
        out["suggestions"].append("曝光偏低：改善封面拍攝、增加關鍵字、在社群分享連結。")

    # 用 LLM 再給 2~3 條建議
    try:
        sys_msg = "你是二手書銷售顧問，請根據摘要，給出 2-3 條具體、可執行的建議，以條列方式。"
        user_msg = "賣家ID: " + seller_id + "\n摘要：\n" + "\n".join(out["summary"])
        llm_out = call_ollama_chat(
            [{"role": "system", "content": sys_msg},
             {"role": "user", "content": user_msg}]
        )
        try:
            j = json.loads(llm_out)
            if isinstance(j.get("advice"), list):
                out["suggestions"].extend(j["advice"])
            else:
                out["suggestions"].append(llm_out)
        except Exception:
            out["suggestions"].append(llm_out)
    except Exception:
        pass

    return out

# ---------------- 商品更新 / 刪除 ----------------
def update_inventory_item(inv_df: pd.DataFrame, book_id: str, new_data: Dict[str,Any]):
    idxs = inv_df.index[inv_df["book_id"] == book_id].tolist()
    if not idxs:
        return inv_df
    idx = idxs[0]
    for k, v in new_data.items():
        inv_df.at[idx, k] = v
    return inv_df

def delete_inventory_item(inv_df: pd.DataFrame, views_df: pd.DataFrame,
                          tx_df: pd.DataFrame, book_id: str):
    inv_df = inv_df[inv_df["book_id"] != book_id].reset_index(drop=True)
    views_df = views_df[views_df["book_id"] != book_id].reset_index(drop=True)
    tx_df = tx_df[~((tx_df["book_id"] == book_id) & (tx_df["buyer"] == ""))].reset_index(drop=True)
    return inv_df, views_df, tx_df

# ================= UI：主體（分頁） =================
st.set_page_config(page_title=APP_TITLE, page_icon="📚", layout="wide")
st.title(APP_TITLE)
st.caption("上傳封面 → AI 自動分類 / 估價 / ESG ｜ 賣家中心：智慧分析 / 曝光回饋 / 成長徽章 / 綠色履歷 ｜ 我的賣場：管理上架書籍")

# 載入後台資料（session）
if "tables" not in st.session_state:
    st.session_state.tables = load_backend_tables()

hist, inv, tx, views, seller_df = st.session_state.tables

# Sidebar：賣家暱稱設定
with st.sidebar:
    st.header("賣家設定")
    current_nick = seller_df[seller_df["seller_id"] == SELLER_ID]["nickname"].values[0] \
        if SELLER_ID in seller_df["seller_id"].values else "我的書店"
    nickname_input = st.text_input("賣家暱稱（可編輯）", value=current_nick)
    verified = True
    st.markdown(f"**賣家 ID**：`{SELLER_ID}`  {'✅ 已驗證' if verified else ''}")
    if st.button("儲存賣家設定"):
        if SELLER_ID not in seller_df["seller_id"].astype(str).tolist():
            seller_df = pd.concat(
                [seller_df, pd.DataFrame([{
                    "seller_id": SELLER_ID,
                    "nickname": nickname_input,
                    "level": 1,
                    "badge": "",
                    "total_sales": 0,
                    "total_esg": 0.0
                }])],
                ignore_index=True
            )
        else:
            idx = seller_df.index[seller_df["seller_id"] == SELLER_ID][0]
            seller_df.at[idx, "nickname"] = nickname_input
        save_seller(seller_df)
        st.session_state.tables = (hist, inv, tx, views, seller_df)
        st.success("已儲存賣家設定")
        st.rerun()

# 分頁：上架書籍 / 賣家中心 / 我的賣場
tab1, tab2, tab3 = st.tabs(["📸 上架書籍", "🧑‍💼 賣家中心", "🛒 我的賣場"])

# ---------- Tab 1：AI 上架書籍 ----------
with tab1:
    hist, inv, tx, views, seller_df = st.session_state.tables
    st.markdown("### 📸 上傳封面並由 AI 自動判斷資訊")

    uploaded = st.file_uploader("上傳書籍封面（JPG/PNG）", type=["png","jpg","jpeg"])

    if uploaded:
        image_bytes = uploaded.read()

        # OCR
        with st.spinner("🔍 OCR 擷取封面文字…"):
            ocr_snips = ""
            if OCR_AVAILABLE:
                try:
                    ocr_snips = ocr_text(image_bytes)
                except Exception:
                    pass

        # LLM 判斷書名、科目
        with st.spinner("🧠 AI 正在分析書籍資訊…"):
            meta = classify_title_subject_with_llm(ocr_snips)
            ai_title = meta["title"]
            ai_subject = meta["subject"]
            ai_isbn = parse_isbn(ocr_snips)

        left, right = st.columns([1, 1])
        with left:
            st.image(image_bytes, caption="上傳封面預覽", use_container_width=True)
            st.caption("AI 將依據封面文字與科目推估合理售價。")

        with right:
            st.markdown("### ✏️ 請確認 / 修改書籍資訊")
            with st.form("confirm_listing"):
                title = st.text_input("書名", ai_title)
                subject = st.selectbox("科目", SUBJECTS,
                                       index=SUBJECTS.index(ai_subject) if ai_subject in SUBJECTS else SUBJECTS.index("其他"))
                condition = st.selectbox("品況", ["S","A","B","C"], index=["S","A","B","C"].index(DEFAULT_CONDITION))
                desc = st.text_area("描述", "可補充：是否有筆記、破損情況、適用科目等")
                isbn = st.text_input("ISBN（可自行修正）", ai_isbn)

                # AI 估價
                pricing = suggest_price_range(hist, subject, condition, ocr_snips)
                suggested_price = pricing["suggested"]
                st.caption(f"AI 建議價格：{suggested_price} 元（區間 {pricing['range'][0]} ~ {pricing['range'][1]}，基準 {pricing['base']}）")
                price = st.number_input("售價（可自行調整）", min_value=0, max_value=5000, value=int(suggested_price))

                submitted = st.form_submit_button("✅ 確認上架")

        if submitted:
            # 生成唯一 book_id
            book_id = "book_" + hashlib.sha1((title + isbn + str(time.time())).encode()).hexdigest()[:12]

            # 儲存封面圖片
            os.makedirs(os.path.join(DATA_DIR, "images"), exist_ok=True)
            image_path = os.path.join(DATA_DIR, "images", f"{book_id}.jpg")
            with open(image_path, "wb") as f:
                f.write(image_bytes)

            # 寫入 inventory
            new_item = {
                "title": title,
                "subject": subject,
                "condition": condition,
                "desc": desc,
                "isbn": isbn,
                "book_id": book_id
            }
            inv = pd.concat([inv, pd.DataFrame([new_item])], ignore_index=True)
            save_inventory(inv)

            # 建立上架交易紀錄（未成交）
            tx = pd.concat([tx, pd.DataFrame([{
                "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "buyer": "",
                "seller": SELLER_ID,
                "title": title,
                "price": price,
                "rating": "",
                "saved_kg": estimate_esg_saving(),
                "scam": "否",
                "tx_id": "tx_" + uuid.uuid4().hex[:10],
                "book_id": book_id
            }])], ignore_index=True)
            save_transactions(tx)

            # 建立曝光追蹤（上架視為一次曝光）
            views = init_book_view(views, book_id)
            views = record_view(views, book_id)
            save_views(views)

            st.session_state.tables = (hist, inv, tx, views, seller_df)
            st.success("🎉 書籍已成功上架！")
            st.rerun()
    else:
        st.info("上傳封面後，AI 會自動產生書名與科目，並給出建議售價，你可以再調整後上架。")

# ---------- Tab 2：賣家中心 ----------
with tab2:
    hist, inv, tx, views, seller_df = st.session_state.tables
    st.markdown("### 賣家中心總覽")

    seller_row = seller_df[seller_df["seller_id"] == SELLER_ID]
    if seller_row.empty:
        st.info("找不到你的賣家資料（請在側邊欄儲存賣家設定）")
    else:
        seller_row = seller_row.iloc[0]
        st.markdown(
            f"**{seller_row['nickname']}**  · ID：`{SELLER_ID}`  · 等級：L{seller_row['level']}  · 勳章：{seller_row['badge'] or '—'}"
        )
        st.write(f"- 累積成交：{seller_row['total_sales']} 筆")
        st.write(f"- 累積減碳：{seller_row['total_esg']:.2f} kgCO₂")

    st.divider()
    st.markdown("#### 智慧分析（基礎 + LLM 建議）")
    if st.button("產生智慧分析建議"):
        analysis = analyze_seller_behavior(SELLER_ID, tx, inv, views)
        st.markdown("**摘要**")
        for s in analysis["summary"]:
            st.write("- " + s)
        st.markdown("**建議**")
        for s in analysis["suggestions"]:
            st.write("- " + str(s))

    st.divider()
    st.markdown("#### 互動回饋（曝光 / 瀏覽熱點）")
    if views.empty:
        st.info("尚無曝光資料")
    else:
        my_views = views[views["book_id"].isin(inv.get("book_id", []))]
        if my_views.empty:
            st.info("你還沒上架任何可追蹤的書籍")
        else:
            topv = my_views.sort_values("views", ascending=False).head(10).reset_index(drop=True)
            st.dataframe(topv, use_container_width=True)
            st.write("提示：曝光較高的書可優先檢查描述與封面以提升轉換率。")

    st.divider()
    st.markdown("#### 賣家成長（等級與徽章）")
    st.write("系統會根據『累積成交筆數』與『累積 ESG 減碳』自動調整等級與徽章。")
    st.dataframe(
        seller_df[seller_df["seller_id"] == SELLER_ID][
            ["seller_id", "nickname", "level", "badge", "total_sales", "total_esg"]
        ].reset_index(drop=True),
        use_container_width=True
    )

    st.divider()
    st.markdown("#### 綠色交易履歷（該賣家交易紀錄）")
    my_tx = tx[tx["seller"] == SELLER_ID].sort_values("time", ascending=False).reset_index(drop=True)
    if my_tx.empty:
        st.info("無交易紀錄（上架會建立紀錄，但 buyer 若為空代表尚未完成成交）")
    else:
        st.dataframe(my_tx[["time","title","price","buyer","saved_kg","tx_id"]].head(50),
                     use_container_width=True)

    st.divider()
    st.markdown("#### 模擬成交（後台操作）")
    st.write("選擇一筆上架紀錄（tx），按下「確認成交」會把 buyer 設為 demo_buyer 並更新賣家成長數據。")
    pending = tx[(tx["seller"] == SELLER_ID) & (tx["buyer"].fillna("") == "")].copy().reset_index(drop=True)
    if pending.empty:
        st.info("目前沒有可標記為成交的上架紀錄。")
    else:
        sel_idx = st.selectbox("選擇要標記為成交的紀錄（tx_id）", pending["tx_id"].tolist())
        price_for_sale = float(pending[pending["tx_id"] == sel_idx]["price"].iloc[0])
        st.write(f"預設成交價格：{price_for_sale:.0f} 元")
        if st.button("確認成交（模擬）"):
            idxs = tx.index[tx["tx_id"] == sel_idx].tolist()
            if idxs:
                idx = idxs[0]
                tx.at[idx, "buyer"] = "demo_buyer"
                tx.at[idx, "time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                save_transactions(tx)

                saved_kg = float(tx.at[idx, "saved_kg"]) if "saved_kg" in tx.columns and not pd.isna(tx.at[idx, "saved_kg"]) \
                           else estimate_esg_saving()
                seller_df = update_seller_after_sale(seller_df, SELLER_ID, saved_kg)
                save_seller(seller_df)

                st.session_state.tables = (hist, inv, tx, views, seller_df)
                st.success("已標記成交，並更新賣家成長數據（成交筆數、ESG）")
                st.rerun()
            else:
                st.error("找不到該交易紀錄，請稍後重試。")

    st.divider()
    st.markdown("#### 後台匯出")
    if st.button("匯出後台 CSV（保存到 data/ ）"):
        save_inventory(inv)
        save_transactions(tx)
        save_views(views)
        save_seller(seller_df)
        st.success("已儲存 CSV 到 data/ 目錄")

# ---------- Tab 3：🛒 我的賣場 ----------
with tab3:
    hist, inv, tx, views, seller_df = st.session_state.tables
    st.markdown("### 🛒 我的賣場（管理上架商品）")

    my_items = inv.copy()
    if my_items.empty:
        st.info("你目前沒有任何上架商品。")
    else:
        st.markdown("#### 已上架商品列表")
        for idx, row in my_items.iterrows():
            book_id = str(row.get("book_id", ""))
            with st.container():
                st.markdown(f"#### {row['title']}  ·  `{book_id}`")
                c1, c2 = st.columns([1, 3])

                with c1:
                    img_path = os.path.join(DATA_DIR, "images", f"{book_id}.jpg")
                    if os.path.exists(img_path):
                        st.image(img_path, use_container_width=True)
                    else:
                        st.write("(無圖片)")

                with c2:
                    st.write(f"科目：{row['subject']}")
                    st.write(f"品況：{row['condition']}")
                    st.write(f"ISBN：{row.get('isbn','') or '（未設定）'}")
                    st.write(f"描述：{row['desc'][:80]}...")

                    # 從 tx 找未成交價格
                    price_rows = tx[(tx["book_id"].astype(str) == book_id) & (tx["buyer"].astype(str) == "")]
                    if not price_rows.empty:
                        cur_price = price_rows["price"].iloc[0]
                        st.write(f"目前售價：{cur_price} 元")
                    else:
                        st.write("目前售價：未設定 / 已成交")

                col_edit, col_del = st.columns([1, 1])
                with col_edit:
                    if st.button(f"✏️ 編輯（{book_id}）", key=f"edit_{book_id}_{idx}"):
                        st.session_state["edit_book"] = book_id
                with col_del:
                    if st.button(f"❌ 刪除（{book_id}）", key=f"del_{book_id}_{idx}"):
                        inv, views, tx = delete_inventory_item(inv, views, tx, book_id)
                        save_inventory(inv)
                        save_views(views)
                        save_transactions(tx)
                        st.session_state.tables = (hist, inv, tx, views, seller_df)
                        st.success("已刪除商品")
                        st.rerun()

        # 編輯表單
        if "edit_book" in st.session_state:
            book_id = st.session_state["edit_book"]
            item_rows = inv[inv["book_id"] == book_id]
            if item_rows.empty:
                st.warning("找不到要編輯的商品（可能已刪除）。")
            else:
                item = item_rows.iloc[0]
                st.markdown("### ✏️ 編輯商品資訊")

                new_title = st.text_input("書名", item["title"])
                new_subject = st.selectbox("科目", SUBJECTS,
                                           index=SUBJECTS.index(item["subject"]) if item["subject"] in SUBJECTS else SUBJECTS.index("其他"))
                new_condition = st.selectbox(
                    "品況", ["S","A","B","C"],
                    index=["S","A","B","C"].index(item["condition"]) if item["condition"] in ["S","A","B","C"] else 1
                )
                new_desc = st.text_area("描述", item["desc"])
                new_isbn = st.text_input("ISBN", item["isbn"])

                # 從 tx 撈未成交價格
                if "book_id" not in tx.columns:
                    tx["book_id"] = ""
                tx_price_rows = tx[(tx["book_id"].astype(str) == str(book_id)) & (tx["buyer"].astype(str) == "")]
                if not tx_price_rows.empty:
                    current_price = int(tx_price_rows["price"].iloc[0])
                else:
                    current_price = 0
                new_price = st.number_input("價格", min_value=0, max_value=5000, value=current_price)

                if st.button("💾 保存修改"):
                    # 更新 inventory
                    inv = update_inventory_item(inv, book_id, {
                        "title": new_title,
                        "subject": new_subject,
                        "condition": new_condition,
                        "desc": new_desc,
                        "isbn": new_isbn
                    })

                    # 更新 tx 中「未成交」的該書價格
                    for idx_tx in tx.index:
                        if str(tx.at[idx_tx, "book_id"]) == str(book_id) and str(tx.at[idx_tx, "buyer"]) == "":
                            tx.at[idx_tx, "price"] = new_price

                    save_inventory(inv)
                    save_transactions(tx)
                    st.session_state.tables = (hist, inv, tx, views, seller_df)

                    st.success("已更新商品資料！")
                    st.session_state.pop("edit_book")
                    st.rerun()

# 最後：把 session state 更新回去
st.session_state.tables = (hist, inv, tx, views, seller_df)
