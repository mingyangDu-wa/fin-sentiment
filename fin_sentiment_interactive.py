#!/usr/bin/env python3
"""
AI 多源财经新闻情绪分析系统（完整版：加权 + 预警 + 回测）
运行: streamlit run app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import akshare as ak
from openai import OpenAI
import re
import json
import sqlite3
from datetime import datetime, timedelta, date
from typing import List, Dict, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FutureTimeoutError
import warnings
import hashlib
import time

warnings.filterwarnings("ignore")

# ---------- 超时工具（Windows 兼容，不使用 signal.SIGALRM）----------
_TIMEOUT_POOL = ThreadPoolExecutor(max_workers=3, thread_name_prefix="timeout_")

def run_with_timeout(fn, timeout_seconds: float, *args, **kwargs):
    """
    在独立线程中执行 fn，若超时则取消并返回错误信息。
    返回 (result, None) 或 (None, error_message)。
    """
    future = _TIMEOUT_POOL.submit(fn, *args, **kwargs)
    try:
        result = future.result(timeout=timeout_seconds)
        return result, None
    except FutureTimeoutError:
        future.cancel()
        return None, f"操作超时（{timeout_seconds} 秒）"
    except Exception as e:
        return None, f"操作失败: {e}"

st.set_page_config(page_title="AI 多源情绪分析", layout="wide")
st.title("📈 AI 多源财经新闻情绪分析系统（含回测）")

# ---------- 常量 ----------
METRIC_SPEC = [
    ("净资产收益率(ROE)",       "ROE"),
    ("基本每股收益",           "EPS"),
    ("营业总收入增长率",       "RevenueYoY"),
    ("归属母公司净利润增长率", "ProfitYoY"),
]

DEFAULT_WEIGHTS = {
    "官方公告": 1.5,
    "财经门户": 1.0,
    "实时电报": 0.7,
}

# ---------- 配置持久化 ----------
CONFIG_FILE = "config.json"
DEFAULT_CONFIG = {
    "watchlist": ["000001", "600036"],
    "source_weights": DEFAULT_WEIGHTS,
    "alert_thresholds": {"low": 4.0, "high": 6.0},
}

def load_config() -> dict:
    try:
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return DEFAULT_CONFIG.copy()

def save_config(cfg: dict):
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

# ---------- 数据库 ----------
def init_db():
    conn = sqlite3.connect("sentiment_history.db")
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS sentiment_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            date TEXT NOT NULL,
            source TEXT NOT NULL,
            title TEXT,
            content_snippet TEXT,
            sentiment TEXT,
            score REAL,
            UNIQUE(symbol, date, title, source)
        )
    """)
    conn.commit()
    conn.close()

init_db()

# ---------- 工具函数 ----------
def auto_prefix(code: str) -> str:
    code = code.strip()
    if code.startswith(("sh", "sz", "bj")):
        return code
    if re.match(r"[0-9]{6}", code):
        if code.startswith(("6", "9")):
            return f"sh{code}"
        elif code.startswith(("0", "2", "3")):
            return f"sz{code}"
        elif code.startswith(("4", "8")):
            return f"bj{code}"
    return f"sh{code}"

@st.cache_data(ttl=600, show_spinner=False)
def get_valuation_data(code: str) -> dict:
    pure = code[-6:] if len(code) > 6 else code
    result = {}
    try:
        pe_df = ak.stock_zh_valuation_baidu(symbol=pure, indicator="市盈率(TTM)", period="近一年")
        if not pe_df.empty:
            result["PE_TTM"] = round(float(pe_df["value"].iloc[-1]), 2)
        pb_df = ak.stock_zh_valuation_baidu(symbol=pure, indicator="市净率", period="近一年")
        if not pb_df.empty:
            result["PB"] = round(float(pb_df["value"].iloc[-1]), 2)
    except Exception:
        pass
    if result:
        return result
    try:
        spot_result, spot_err = run_with_timeout(ak.stock_zh_a_spot_em, 8.0)
        if not spot_err and spot_result is not None and not spot_result.empty:
            row = spot_result[spot_result["代码"] == pure]
            if not row.empty:
                r = row.iloc[0]
                pe = r.get("市盈率-动态")
                pb = r.get("市净率")
                if pe is not None and pd.notna(pe) and pe != "-":
                    result["PE_TTM"] = round(float(pe), 2)
                if pb is not None and pd.notna(pb) and pb != "-":
                    result["PB"] = round(float(pb), 2)
    except Exception:
        pass
    return result

@st.cache_data(ttl=600, show_spinner="正在获取财务数据...")
def get_financial_data(code: str, periods: int = 4) -> pd.DataFrame:
    raw = ak.stock_financial_abstract(symbol=code)
    if raw.empty:
        raise ValueError(f"未获取到股票 {code} 的财务数据")
    metric_names = [m[0] for m in METRIC_SPEC]
    mask = raw["指标"].isin(metric_names)
    if not mask.any():
        raise ValueError("未找到匹配的财务指标")
    subset = raw[mask].copy()
    date_cols = [c for c in subset.columns if c not in ("选项", "指标")]
    records = []
    for _, row in subset.iterrows():
        metric_name = row["指标"]
        col_name = dict(METRIC_SPEC).get(metric_name, metric_name)
        for d in date_cols:
            val = row[d]
            if pd.isna(val) or val == "False" or val is False:
                continue
            records.append({"报告期": d, col_name: pd.to_numeric(val, errors="coerce")})
    df = pd.DataFrame(records).groupby("报告期", as_index=False).first()
    if df.empty:
        raise ValueError("解析后无有效财务数据")
    df["报告期"] = pd.to_datetime(df["报告期"], format="%Y%m%d")
    df = df.sort_values("报告期").tail(periods).set_index("报告期")
    val = get_valuation_data(code)
    for k, v in val.items():
        df[k] = v
    return df

@st.cache_data(ttl=3600, show_spinner=False)
def get_stock_name(code: str) -> str:
    try:
        mapping = ak.stock_info_a_code_name()
        row = mapping[mapping["code"] == code]
        if not row.empty:
            return row.iloc[0]["name"]
    except Exception:
        pass
    return ""

@st.cache_data(ttl=300, show_spinner=False)
def _fetch_cls_global_news(timeout: float = 12.0) -> pd.DataFrame:
    """下载全量财联社电报（缓存 5 分钟），带超时保护。"""
    result, err = run_with_timeout(
        lambda: ak.stock_info_global_cls(symbol="全部"),
        timeout
    )
    if err:
        st.toast(f"财联社电报获取: {err}", icon="⚠️")
        return pd.DataFrame()
    if result is None or result.empty:
        return pd.DataFrame()
    return result

def fetch_cls_telegraph(symbol: str, max_items: int = 5) -> pd.DataFrame:
    try:
        df = _fetch_cls_global_news()
        if df.empty:
            return pd.DataFrame()
        pure_code = symbol[-6:]
        stock_name = get_stock_name(pure_code)
        keywords = [pure_code]
        if stock_name:
            keywords.append(stock_name)
        pattern = "|".join(keywords)
        mask = df["标题"].str.contains(pattern, na=False) | df["内容"].str.contains(pattern, na=False)
        filtered = df[mask].head(max_items).copy()
        if filtered.empty:
            return pd.DataFrame()
        filtered["内容"] = filtered["内容"].str.replace(r"\s+", " ", regex=True)
        filtered["时间"] = pd.to_datetime(
            filtered["发布日期"].astype(str) + " " + filtered["发布时间"].astype(str), errors="coerce"
        )
        filtered["来源"] = "财联社"
        filtered["分类"] = "实时电报"
        filtered.rename(columns={"标题": "标题", "内容": "内容"}, inplace=True)
        return filtered[["标题", "内容", "时间", "来源", "分类"]]
    except Exception as e:
        st.warning(f"获取财联社电报失败: {e}")
        return pd.DataFrame()

def fetch_multi_source_news(symbol: str, max_per_source: int = 5,
                           progress_callback=None) -> pd.DataFrame:
    all_news = []
    pure_code = symbol[-6:] if len(symbol) > 6 else symbol

    if progress_callback:
        progress_callback("东方财富新闻")

    try:
        em_result, em_err = run_with_timeout(
            lambda: ak.stock_news_em(symbol=pure_code),
            15.0
        )
        if em_err:
            st.toast(f"东方财富新闻: {em_err}", icon="⚠️")
            em_df = None
        else:
            em_df = em_result
        if em_df is not None and not em_df.empty:
            em_df = em_df[["新闻标题", "新闻内容", "发布时间"]].head(max_per_source).copy()
            em_df["新闻内容"] = em_df["新闻内容"].str.replace(r"\s+", " ", regex=True)
            em_df.rename(columns={"新闻标题": "标题", "新闻内容": "内容", "发布时间": "时间"}, inplace=True)
            em_df["来源"] = "东方财富"
            em_df["分类"] = "财经门户"
            all_news.append(em_df)
    except Exception as e:
        st.warning(f"获取东方财富新闻失败: {e}")

    if progress_callback:
        progress_callback("巨潮资讯公告")

    try:
        today_str = date.today().strftime("%Y%m%d")
        notice_result, notice_err = run_with_timeout(
            lambda: ak.stock_notice_report(symbol="全部", date=today_str),
            15.0
        )
        if notice_err:
            st.toast(f"公告获取: {notice_err}", icon="⚠️")
            notice_df = None
        else:
            notice_df = notice_result
        if notice_df is not None and not notice_df.empty:
            mask = notice_df["代码"].str.fullmatch(pure_code, na=False)
            notice_df = notice_df[mask].head(max_per_source).copy()
            if not notice_df.empty:
                notice_df = notice_df.rename(columns={"公告标题": "标题", "公告日期": "时间"})
                notice_df["内容"] = notice_df["标题"]
                notice_df["时间"] = pd.to_datetime(notice_df["时间"], errors="coerce")
                notice_df["来源"] = "巨潮资讯"
                notice_df["分类"] = "官方公告"
                all_news.append(notice_df[["标题", "内容", "时间", "来源", "分类"]])
    except Exception as e:
        st.warning(f"获取公告失败: {e}")

    if progress_callback:
        progress_callback("财联社电报")

    cls_df = fetch_cls_telegraph(symbol, max_per_source)
    if not cls_df.empty:
        all_news.append(cls_df)

    if not all_news:
        return pd.DataFrame()

    final = pd.concat(all_news, ignore_index=True)
    final["内容"] = final["内容"].fillna("").str.replace(r"\s+", " ", regex=True).str.strip()
    final["标题"] = final["标题"].str.replace(r"\s+", " ", regex=True).str.strip()
    final = final[final["内容"].str.len() >= 15]
    final = final.drop_duplicates(subset=["标题"])
    final["_content_prefix"] = final["内容"].str[:60]
    final = final.drop_duplicates(subset=["_content_prefix"])
    final = final.drop(columns=["_content_prefix"])
    final["时间"] = pd.to_datetime(final["时间"], errors="coerce")
    final = final.sort_values("时间", ascending=False)
    return final

@st.cache_data(ttl=3600, show_spinner=False)
def cached_sentiment(text_hash: str, text: str, api_key: str) -> Dict:
    prompt = (
        "你是一位金融分析师。请分析以下财经新闻的情感倾向，"
        "用 JSON 格式回复：{\"sentiment\": \"positive/negative/neutral\", \"score\": 0-10之间的整数}。"
        f"新闻：{text}"
    )
    try:
        client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=50,
        )
        content = response.choices[0].message.content.strip()
        res = json.loads(content)
        return {"sentiment": res.get("sentiment", "neutral").lower(), "score": int(res.get("score", 5))}
    except json.JSONDecodeError:
        return {"sentiment": "neutral", "score": 5}
    except Exception:
        return {"sentiment": "neutral", "score": 5}

def analyze_single(text: str, api_key: str) -> Dict:
    text_hash = hashlib.md5(text.encode()).hexdigest()
    return cached_sentiment(text_hash, text, api_key)

def batch_analyze(texts: List[str], api_key: str, max_workers: int = 5) -> List[Dict]:
    results = [None] * len(texts)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_idx = {executor.submit(analyze_single, text, api_key): idx for idx, text in enumerate(texts)}
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                results[idx] = future.result()
            except Exception:
                results[idx] = {"sentiment": "neutral", "score": 5}
    return results

def save_to_db(symbol: str, news_df: pd.DataFrame, sentiments: List[Dict]):
    conn = sqlite3.connect("sentiment_history.db")
    c = conn.cursor()
    today_str = date.today().isoformat()
    for i, row in news_df.iterrows():
        if i >= len(sentiments):
            break
        try:
            c.execute("""
                INSERT OR IGNORE INTO sentiment_records
                (symbol, date, source, title, content_snippet, sentiment, score)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                symbol, today_str, row["来源"], row["标题"],
                row["内容"][:200] if isinstance(row["内容"], str) else "",
                sentiments[i]["sentiment"], sentiments[i]["score"]
            ))
        except:
            pass
    conn.commit()
    conn.close()

def load_weighted_history(symbol: str, days: int = 30, weights: Dict[str, float] = None) -> pd.DataFrame:
    if weights is None:
        weights = DEFAULT_WEIGHTS
    conn = sqlite3.connect("sentiment_history.db")
    query = """
        SELECT date, source, score
        FROM sentiment_records
        WHERE symbol = ? AND date >= date('now', ? || ' days')
    """
    raw_df = pd.read_sql_query(query, conn, params=(symbol, f"-{days}"))
    conn.close()
    if raw_df.empty:
        return pd.DataFrame()
    raw_df["weight"] = raw_df["source"].map(weights).fillna(1.0)
    weighted = raw_df.groupby("date").apply(
        lambda g: pd.Series({
            "avg_score": (g["score"] * g["weight"]).sum() / g["weight"].sum(),
            "count": len(g)
        }),
        include_groups=False
    ).reset_index()
    weighted["date"] = pd.to_datetime(weighted["date"])
    weighted = weighted.set_index("date").sort_index()
    return weighted

def compute_sentiment_index(hist_df: pd.DataFrame, span: int = 3) -> pd.DataFrame:
    if hist_df.empty or "avg_score" not in hist_df.columns:
        return hist_df
    df = hist_df.copy()
    df["sentiment_index"] = df["avg_score"].ewm(span=span, adjust=False).mean()
    return df

@st.cache_data(ttl=3600, show_spinner="正在获取股价数据...")
def get_stock_hist(code: str, days: int = 60) -> pd.DataFrame:
    end = date.today().strftime("%Y%m%d")
    start = (date.today() - timedelta(days=days)).strftime("%Y%m%d")
    symbol = auto_prefix(code)

    def _try_fetch(fetch_fn):
        for attempt in range(2):
            try:
                df = fetch_fn()
                if df is not None and not df.empty:
                    return df
            except Exception:
                if attempt == 0:
                    time.sleep(1.5)
        return None

    df = _try_fetch(lambda: ak.stock_zh_a_daily(symbol=symbol, start_date=start, end_date=end, adjust="qfq"))
    if df is None:
        df = _try_fetch(lambda: ak.stock_zh_a_hist(symbol=code, period="daily", start_date=start, end_date=end, adjust="qfq"))

    if df is None or df.empty:
        return pd.DataFrame()

    date_col = "date" if "date" in df.columns else "日期"
    close_col = "close" if "close" in df.columns else "收盘"
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col)
    return df[[close_col]].rename(columns={close_col: "close"})

# ---------- 回测函数 ----------
def backtest_strategy(
    sentiment_df: pd.DataFrame,
    price_df: pd.DataFrame,
    threshold: float = 5.0,
    signal_lag: int = 1
) -> Dict:
    """
    简易情绪策略回测。
    sentiment_df: index=date, 包含 'sentiment_index' 列
    price_df: index=date, 包含 'close' 列
    threshold: 情绪指数阈值，高于则做多
    signal_lag: 信号延迟天数（默认1，即当天信号次交易日执行）
    返回绩效字典。
    """
    # 合并对齐
    merged = price_df.join(sentiment_df, how="inner")
    if merged.empty:
        return {"error": "情绪数据与股价日期无交集，请先积累更多历史情绪数据（建议至少5个交易日）"}
    if len(merged) < 5:
        return {"error": f"回测区间仅 {len(merged)} 个交易日（至少需要5天）。请先每日运行新闻分析积累历史数据"}

    # 生成信号：T-1 日情绪 > 阈值 → T 日持仓（信号滞后1天，模拟"次日开盘执行"）
    merged["prev_sentiment"] = merged["sentiment_index"].shift(signal_lag)
    merged["position"] = np.where(merged["prev_sentiment"] > threshold, 1.0, 0.0)
    merged["position"] = merged["position"].fillna(0.0)

    # 日收益率：当日收盘 / 前一日收盘 - 1
    merged["daily_return"] = merged["close"].pct_change().fillna(0.0)

    # 策略收益：当日仓位(已含信号滞后) × 当日收益
    merged["strategy_return"] = merged["position"] * merged["daily_return"]
    # 基准收益：始终满仓
    merged["benchmark_return"] = merged["daily_return"]

    # 净值
    merged["strategy_nav"] = (1 + merged["strategy_return"]).cumprod()
    merged["benchmark_nav"] = (1 + merged["benchmark_return"]).cumprod()

    # 绩效计算
    def calc_performance(returns):
        if len(returns) < 2:
            return {}
        annual_return = returns.mean() * 252
        annual_vol = returns.std() * np.sqrt(252)
        sharpe = (annual_return - 0.02) / annual_vol if annual_vol > 0 else 0
        cum = (1 + returns).cumprod()
        running_max = cum.cummax()
        drawdown = (cum - running_max) / running_max
        max_dd = drawdown.min()
        win_rate = (returns > 0).mean()
        return {
            "年化收益率": f"{annual_return:.2%}",
            "年化波动率": f"{annual_vol:.2%}",
            "夏普比率": f"{sharpe:.2f}",
            "最大回撤": f"{max_dd:.2%}",
            "胜率": f"{win_rate:.2%}"
        }

    strat_perf = calc_performance(merged["strategy_return"])
    bench_perf = calc_performance(merged["benchmark_return"])

    return {
        "merged": merged,
        "strat_perf": strat_perf,
        "bench_perf": bench_perf
    }

# ---------- 预警相关 ----------
def get_latest_sentiment_indices(weights: Dict[str, float]) -> Dict[str, Optional[float]]:
    indices = {}
    for code in st.session_state.watchlist:
        symbol = auto_prefix(code)
        hist = load_weighted_history(symbol, days=10, weights=weights)
        if hist.empty or len(hist) < 2:
            indices[code] = None
            continue
        sent_df = compute_sentiment_index(hist, span=3)
        indices[code] = round(sent_df["sentiment_index"].iloc[-1], 2)
    return indices

def check_alert(score: float, low_thresh: float, high_thresh: float) -> str:
    if score <= low_thresh:
        return "😱 极度负面"
    elif score >= high_thresh:
        return "🥳 过度乐观"
    else:
        return "😐 中性"

# ---------- session_state ----------
# 加载持久化配置
cfg = load_config()

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
if "api_key" not in st.session_state:
    st.session_state.api_key = ""
if "client" not in st.session_state:
    st.session_state.client = None
if "watchlist" not in st.session_state:
    st.session_state.watchlist = cfg.get("watchlist", ["000001", "600036"])
if "batch_results" not in st.session_state:
    st.session_state.batch_results = {}
if "alert_thresholds" not in st.session_state:
    st.session_state.alert_thresholds = cfg.get("alert_thresholds", {"low": 4.0, "high": 6.0})
if "source_weights" not in st.session_state:
    st.session_state.source_weights = cfg.get("source_weights", DEFAULT_WEIGHTS.copy())

# ---------- 登录页面 ----------
if not st.session_state.authenticated:
    # 隐藏侧边栏
    st.markdown("""
    <style>
        [data-testid="stSidebar"] { display: none; }
        [data-testid="stSidebarCollapsedControl"] { display: none; }
        .stAppHeader { display: none; }
    </style>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("<br><br>", unsafe_allow_html=True)
        st.title("📈 AI 多源财经新闻情绪分析系统")
        st.markdown("---")
        st.subheader("🔑 配置 API Key")
        input_key = st.text_input(
            "DeepSeek API Key",
            value=st.session_state.api_key,
            type="password",
            placeholder="sk-... 在此粘贴您的 API Key"
        )
        st.caption("💡 首次使用请先在 [DeepSeek 开放平台](https://platform.deepseek.com) 获取 API Key")

        if st.button("🚀 进入系统", type="primary", use_container_width=True):
            if not input_key.strip():
                st.error("请输入 API Key")
            else:
                st.session_state.api_key = input_key.strip()
                st.session_state.client = OpenAI(
                    api_key=input_key.strip(), base_url="https://api.deepseek.com"
                )
                st.session_state.authenticated = True
                st.rerun()

        st.markdown("---")
        st.caption("您的 API Key 仅保存在当前会话中，不会上传或泄露。")

    # 隐藏原本的 title（登录页面已有）
    st.markdown("<style>.stTitle { display: none; }</style>", unsafe_allow_html=True)
    st.stop()

# ---------- 侧边栏 ----------
with st.sidebar:
    st.header("🔧 设置")

    st.header("⭐ 自选股管理")
    new_code = st.text_input("添加新股票代码", "")
    if st.button("添加") and new_code:
        new_code = new_code.strip()
        if re.match(r"^[0-9]{6}$", new_code):
            if new_code not in st.session_state.watchlist:
                st.session_state.watchlist.append(new_code)
                save_config({"watchlist": st.session_state.watchlist,
                             "source_weights": st.session_state.source_weights,
                             "alert_thresholds": st.session_state.alert_thresholds})
        else:
            st.warning("请输入六位数字代码")
    st.write("当前自选股：")
    for i, code in enumerate(st.session_state.watchlist):
        col1, col2 = st.columns([4, 1])
        col1.write(code)
        if col2.button("×", key=f"del_{i}"):
            st.session_state.watchlist.remove(code)
            save_config({"watchlist": st.session_state.watchlist,
                         "source_weights": st.session_state.source_weights,
                         "alert_thresholds": st.session_state.alert_thresholds})
            st.rerun()

    with st.expander("⚖️ 来源权重设置"):
        weights = {}
        weights["官方公告"] = st.slider("官方公告权重", 0.0, 2.0, st.session_state.source_weights.get("官方公告", 1.5), 0.1)
        weights["财经门户"] = st.slider("财经门户权重", 0.0, 2.0, st.session_state.source_weights.get("财经门户", 1.0), 0.1)
        weights["实时电报"] = st.slider("实时电报权重", 0.0, 2.0, st.session_state.source_weights.get("实时电报", 0.7), 0.1)
        if st.button("应用权重"):
            st.session_state.source_weights = weights
            save_config({"watchlist": st.session_state.watchlist,
                         "source_weights": weights,
                         "alert_thresholds": st.session_state.alert_thresholds})
            st.success("权重已更新")

    st.markdown("---")
    st.header("📊 市场情绪概览")
    if st.button("刷新概览"):
        conn = sqlite3.connect("sentiment_history.db")
        raw = pd.read_sql_query("""
            SELECT source, score FROM sentiment_records
            WHERE date >= date('now', '-3 days')
        """, conn)
        conn.close()
        if not raw.empty:
            w = st.session_state.source_weights
            raw["weight"] = raw["source"].map(w).fillna(1.0)
            avg = (raw["score"] * raw["weight"]).sum() / raw["weight"].sum()
            st.metric("近3天加权情绪均分", f"{avg:.1f}")
            st.metric("新闻总数", len(raw))
        else:
            st.info("暂无数据")

    st.markdown("---")
    st.header("⚡ 情绪预警设置")
    low_th = st.slider("悲观阈值", 0.0, 10.0, st.session_state.alert_thresholds["low"], 0.5)
    high_th = st.slider("乐观阈值", 0.0, 10.0, st.session_state.alert_thresholds["high"], 0.5)
    st.session_state.alert_thresholds = {"low": low_th, "high": high_th}
    if st.button("📋 查看当前预警"):
        with st.spinner("计算加权情绪指数..."):
            indices = get_latest_sentiment_indices(st.session_state.source_weights)
            st.write("**自选股预警状态**")
            for code, idx in indices.items():
                if idx is None:
                    st.write(f"{code} : ⚠️ 数据不足")
                else:
                    status = check_alert(idx, low_th, high_th)
                    color = "red" if "负面" in status else ("orange" if "过度" in status else "green")
                    st.markdown(f"<span style='color:{color}'>{code} : {idx} - {status}</span>", unsafe_allow_html=True)
    st.markdown("---")
    st.header("🗃️ 数据库状态")
    if st.button("刷新状态"):
        conn = sqlite3.connect("sentiment_history.db")
        for code in st.session_state.watchlist:
            symbol = auto_prefix(code)
            row = conn.execute("""
                SELECT MIN(date) as first_date, MAX(date) as last_date,
                       COUNT(DISTINCT date) as days
                FROM sentiment_records WHERE symbol=?
            """, (symbol,)).fetchone()
            if row and row[0]:
                st.write(f"{code}: {row[0]} ~ {row[1]}  覆盖 {row[2]} 天")
            else:
                st.write(f"{code}: 暂无数据")
        conn.close()

    st.markdown("---")
    st.header("⏰ 每日自动更新")
    # 查询最近更新日期
    conn = sqlite3.connect("sentiment_history.db")
    last_dates = {}
    for code in st.session_state.watchlist:
        symbol = auto_prefix(code)
        row = conn.execute(
            "SELECT MAX(date) FROM sentiment_records WHERE symbol=?", (symbol,)
        ).fetchone()
        if row and row[0]:
            last_dates[code] = row[0]
    conn.close()

    if last_dates:
        latest = max(last_dates.values())
        st.caption(f"最近更新: {latest}")
    else:
        st.caption("尚未更新过数据")

    if st.button("🔄 立即更新全部自选股", use_container_width=True):
        with st.spinner("正在更新..."):
            api_key = st.session_state.api_key
            for code in st.session_state.watchlist:
                symbol = auto_prefix(code)
                news_df = fetch_multi_source_news(symbol)
                if not news_df.empty:
                    texts = [f"{row['标题']}。{row['内容']}" for _, row in news_df.iterrows()]
                    sentiments = batch_analyze(texts, api_key, max_workers=5)
                    save_to_db(symbol, news_df, sentiments)
            # Refresh results
            if "batch_results" in st.session_state:
                st.session_state.batch_results = {}
        st.success("每日更新完成")
        st.rerun()

    st.caption("💡 提示: 可配置 cron / 任务计划程序定时执行 `python daily_update.py`")

# ---------- 主区域 ----------
tab1, tab2, tab3, tab4 = st.tabs(["📰 新闻分析", "📊 财务指标", "📈 情绪-股价", "📉 策略回测"])

def _build_records(news_df, sentiments):
    records = []
    for i, row in news_df.iterrows():
        s = sentiments[i]
        records.append({
            "时间": row["时间"],
            "来源": row["来源"],
            "分类": row["分类"],
            "标题": row["标题"],
            "内容摘要": row["内容"][:150] + "...",
            "情感": s["sentiment"],
            "强度": s["score"]
        })
    return records

def _display_stock_result(symbol, code, records, val):
    col1, col2 = st.columns(2)
    col1.metric("市盈率(动态)", f"{val.get('PE_TTM', 'N/A')}")
    col2.metric("市净率", f"{val.get('PB', 'N/A')}")
    if not records:
        st.info("暂无新闻")
        return
    st.markdown("**新闻列表 (按分类)**")
    for cat in ["官方公告", "财经门户", "实时电报"]:
        cat_records = [r for r in records if r["分类"] == cat]
        if cat_records:
            st.write(f"**{cat}**")
            st.dataframe(pd.DataFrame(cat_records), use_container_width=True)
    sentiment_counts = pd.Series([r["情感"] for r in records]).value_counts()
    fig, ax = plt.subplots(figsize=(3, 3))
    ax.pie(sentiment_counts, labels=sentiment_counts.index, autopct="%1.1f%%",
           colors=["#2ecc71", "#e74c3c", "#95a5a6"], startangle=90)
    ax.set_title(f"{symbol} 情感分布")
    st.pyplot(fig)

# ---- Tab1 ----
with tab1:
    st.subheader("自选股新闻情感分析")
    if not st.session_state.watchlist:
        st.info("请先添加自选股")
    else:
        col_btn, col_info = st.columns([2, 3])
        with col_btn:
            do_batch = st.button("🚀 一键刷新全部自选股", type="primary")
        with col_info:
            if st.session_state.batch_results:
                st.caption(f"已有 {len(st.session_state.batch_results)} 只缓存结果")

        if do_batch:
            progress_bar = st.progress(0)
            status_text = st.empty()
            source_text = st.empty()
            total_stocks = len(st.session_state.watchlist)
            api_key = st.session_state.api_key
            new_results = {}
            for idx, code in enumerate(st.session_state.watchlist):
                symbol = auto_prefix(code)
                status_text.text(f"🔍 获取 {symbol} ({code}) 新闻  [{idx+1}/{total_stocks}]")
                news_df = fetch_multi_source_news(
                    symbol,
                    progress_callback=lambda src: source_text.text(f"  [{src}] 正在获取...")
                )
                source_text.empty()
                records = []
                val = get_valuation_data(code)
                if not news_df.empty:
                    texts = [f"{row['标题']}。{row['内容']}" for _, row in news_df.iterrows()]
                    status_text.text(f"🤖 分析 {symbol} 情感  [{idx+1}/{total_stocks}]")
                    sentiments = batch_analyze(texts, api_key, max_workers=5)
                    save_to_db(symbol, news_df, sentiments)
                    records = _build_records(news_df, sentiments)
                new_results[code] = {"records": records, "valuation": val}
                progress_bar.progress((idx + 1) / total_stocks)
            st.session_state.batch_results = new_results
            status_text.empty()
            progress_bar.empty()
            save_config({"watchlist": st.session_state.watchlist,
                         "source_weights": st.session_state.source_weights,
                         "alert_thresholds": st.session_state.alert_thresholds})
            st.success(f"✅ 全部完成！共分析 {total_stocks} 只股票")

        if st.session_state.batch_results:
            for code in st.session_state.watchlist:
                symbol = auto_prefix(code)
                cached = st.session_state.batch_results.get(code, {})
                records = cached.get("records", [])
                val = cached.get("valuation", get_valuation_data(code))
                has_data = bool(records)
                with st.expander(f"📌 {symbol} ({code})", expanded=has_data):
                    _display_stock_result(symbol, code, records, val)
                    if st.button(f"🔄 单独刷新 {code}", key=f"refresh_{code}"):
                        with st.spinner(f"正在获取 {symbol} 的多源新闻..."):
                            source_text = st.empty()
                            news_df = fetch_multi_source_news(
                                symbol,
                                progress_callback=lambda src: source_text.text(f"  [{src}] ...")
                            )
                            source_text.empty()
                            val_fresh = get_valuation_data(code)
                            if news_df.empty:
                                st.warning("暂无新闻")
                                st.session_state.batch_results[code] = {"records": [], "valuation": val_fresh}
                            else:
                                texts = [f"{row['标题']}。{row['内容']}" for _, row in news_df.iterrows()]
                                sentiments = batch_analyze(texts, st.session_state.api_key, max_workers=5)
                                save_to_db(symbol, news_df, sentiments)
                                new_records = _build_records(news_df, sentiments)
                                st.session_state.batch_results[code] = {"records": new_records, "valuation": val_fresh}
                                st.rerun()

# ---- Tab2 ----
with tab2:
    st.subheader("📊 最近四期财务指标对比")
    if st.session_state.watchlist:
        sel_code = st.selectbox("选择股票", st.session_state.watchlist)
        if sel_code:
            try:
                fin_df = get_financial_data(sel_code)
                fin_disp = fin_df.T
                fin_disp.columns = [c.strftime("%Y-%m-%d") for c in fin_disp.columns]
                rev_map = {v: k for k, v in dict(METRIC_SPEC).items()}
                rev_map.update({"PE_TTM": "市盈率(动态)", "PB": "市净率"})
                fin_disp.rename(index=rev_map, inplace=True)
                fin_disp.index.name = "财务指标"
                st.dataframe(fin_disp.style.format("{:.2f}"), use_container_width=True)
            except Exception as e:
                st.error(f"财务数据获取失败: {e}")
    else:
        st.info("请先添加自选股")

# ---- Tab3 ----
with tab3:
    st.subheader("📈 加权情绪指数与股价联动")
    if st.session_state.watchlist:
        hist_code = st.selectbox("选择股票", st.session_state.watchlist, key="hist_sel")
        if hist_code:
            symbol = auto_prefix(hist_code)
            raw_hist = load_weighted_history(symbol, days=60, weights=st.session_state.source_weights)
            if raw_hist.empty:
                st.info("暂无历史情绪数据，请先对股票进行新闻分析")
            else:
                sent_df = compute_sentiment_index(raw_hist, span=3)
                price_df = get_stock_hist(hist_code, days=60)
                if price_df.empty:
                    st.warning("无法获取股价数据")
                else:
                    merged = sent_df.join(price_df, how="inner")
                    if merged.empty:
                        st.info("情绪数据与股价日期无交集")
                    else:
                        fig, ax1 = plt.subplots(figsize=(10, 5))
                        ax2 = ax1.twinx()
                        ax1.plot(merged.index, merged["close"], color="#3498db", linewidth=2, label="股价(前复权)")
                        ax2.plot(merged.index, merged["sentiment_index"], color="#e67e22", linewidth=2, linestyle="--", label="加权情绪指数")
                        ax1.set_xlabel("日期")
                        ax1.set_ylabel("股价（元）", color="#3498db")
                        ax2.set_ylabel("情绪指数", color="#e67e22")
                        ax1.tick_params(axis="y", labelcolor="#3498db")
                        ax2.tick_params(axis="y", labelcolor="#e67e22")
                        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
                        ax1.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
                        fig.suptitle(f"{symbol} ({hist_code})  加权情绪指数 vs 股价", fontsize=14, fontweight="bold")
                        fig.autofmt_xdate()
                        ax1.grid(True, alpha=0.3)
                        fig.legend(loc="upper left", bbox_to_anchor=(0.1, 0.9))
                        st.pyplot(fig)

                        low, high = st.session_state.alert_thresholds["low"], st.session_state.alert_thresholds["high"]
                        latest_score = merged["sentiment_index"].iloc[-1]
                        alert_status = check_alert(latest_score, low, high)
                        color = "red" if "负面" in alert_status else ("orange" if "过度" in alert_status else "green")
                        st.markdown(f"**最新加权情绪指数:** {latest_score:.2f}  <span style='color:{color}'>({alert_status})</span>", unsafe_allow_html=True)
    else:
        st.info("请先添加自选股")

# ---- Tab4 策略回测 ----
with tab4:
    st.subheader("📉 情绪策略回测")
    if not st.session_state.watchlist:
        st.info("请先添加自选股")
    else:
        col_code, col_date, col_thresh = st.columns(3)
        with col_code:
            bt_code = st.selectbox("回测股票", st.session_state.watchlist, key="bt_sel")
        today = date.today()
        with col_date:
            bt_start = st.date_input("开始日期", value=today - timedelta(days=60), max_value=today - timedelta(days=1))
        with col_thresh:
            bt_threshold = st.slider("情绪阈值（做多）", 0.0, 10.0, 5.0, 0.5)

        # 显示当前数据状态
        symbol_preview = auto_prefix(bt_code)
        preview_hist = load_weighted_history(symbol_preview, days=365, weights=st.session_state.source_weights)
        data_days = len(preview_hist)
        if data_days == 0:
            st.warning("⚠️ 该股暂无情绪数据，请先在 Tab1 中运行新闻分析")
        elif data_days < 5:
            st.info(f"📊 当前仅 {data_days} 天情绪数据，建议每日运行新闻分析积累至少 5 天后再回测")
        else:
            st.success(f"✅ 已有 {data_days} 天情绪数据，可进行回测")

        if st.button("▶️ 开始回测", disabled=(data_days == 0)):
            if bt_start >= today:
                st.warning("开始日期必须在今天之前")
            else:
                with st.spinner("加载数据并计算策略..."):
                    symbol = auto_prefix(bt_code)
                    # 获取加权历史情绪（需要足够天数）
                    hist_days = (today - bt_start).days + 10  # 多取10天用于平滑
                    weighted_hist = load_weighted_history(symbol, days=hist_days, weights=st.session_state.source_weights)
                    if weighted_hist.empty:
                        st.error("无历史情绪数据，请先对该股进行新闻分析")
                    else:
                        sent_idx = compute_sentiment_index(weighted_hist, span=3)
                        # 获取股价
                        price = get_stock_hist(bt_code, days=hist_days + 5)
                        if price.empty:
                            st.error("无法获取股价数据")
                        else:
                            # 对齐回测区间
                            sent_idx = sent_idx[sent_idx.index >= pd.Timestamp(bt_start)]
                            price = price[price.index >= pd.Timestamp(bt_start)]
                            if sent_idx.empty or price.empty:
                                st.error("回测区间内无数据")
                            else:
                                result = backtest_strategy(sent_idx, price, bt_threshold)
                                if "error" in result:
                                    st.error(result["error"])
                                else:
                                    merged = result["merged"]
                                    st.success("回测完成！")

                                    # 绩效表
                                    st.write("### 绩效对比")
                                    perf_df = pd.DataFrame({
                                        "指标": ["年化收益率", "年化波动率", "夏普比率", "最大回撤", "胜率"],
                                        "策略": [result["strat_perf"].get(k, "-") for k in ["年化收益率", "年化波动率", "夏普比率", "最大回撤", "胜率"]],
                                        "基准(买入持有)": [result["bench_perf"].get(k, "-") for k in ["年化收益率", "年化波动率", "夏普比率", "最大回撤", "胜率"]]
                                    })
                                    st.table(perf_df)

                                    # 净值曲线
                                    st.write("### 净值曲线")
                                    fig, ax = plt.subplots(figsize=(10, 5))
                                    ax.plot(merged.index, merged["strategy_nav"], label="情绪策略", color="#e67e22", linewidth=2)
                                    ax.plot(merged.index, merged["benchmark_nav"], label="基准(买入持有)", color="#3498db", linewidth=2, alpha=0.7)
                                    ax.set_xlabel("日期")
                                    ax.set_ylabel("净值")
                                    ax.set_title(f"{symbol} 策略回测 (阈值={bt_threshold})")
                                    ax.legend()
                                    ax.grid(True, alpha=0.3)
                                    st.pyplot(fig)

                                    # 每日仓位表
                                    with st.expander("查看每日信号"):
                                        signal_df = merged[["position", "prev_sentiment", "strategy_return", "benchmark_return"]].copy()
                                        signal_df.columns = ["持仓", "前日情绪", "策略收益", "基准收益"]
                                        st.dataframe(signal_df)