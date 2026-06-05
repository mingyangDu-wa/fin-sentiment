#!/usr/bin/env python3
"""
每日自动更新脚本：抓取自选股新闻，情感分析，存入数据库。
可通过 crontab 或任务计划程序每天定时执行。
"""
import os
import re
import json
import sqlite3
import hashlib
import warnings
from datetime import date
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FutureTimeoutError

import akshare as ak
import pandas as pd
from openai import OpenAI

warnings.filterwarnings("ignore")

# ---------- 超时工具 ----------
_TIMEOUT_POOL = ThreadPoolExecutor(max_workers=3, thread_name_prefix="daily_timeout_")

def run_with_timeout(fn, timeout_seconds: float, *args, **kwargs):
    future = _TIMEOUT_POOL.submit(fn, *args, **kwargs)
    try:
        result = future.result(timeout=timeout_seconds)
        return result, None
    except FutureTimeoutError:
        future.cancel()
        return None, f"操作超时（{timeout_seconds} 秒）"
    except Exception as e:
        return None, f"操作失败: {e}"

# ---------- 配置 ----------
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not DEEPSEEK_API_KEY:
    raise EnvironmentError("请设置环境变量 DEEPSEEK_API_KEY")

# 自选股列表 — 从 config.json 读取，与仪表板保持一致
CONFIG_FILE = "config.json"
try:
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    WATCHLIST = cfg.get("watchlist", ["000001", "600036"])
except (FileNotFoundError, json.JSONDecodeError):
    WATCHLIST = ["000001", "600036"]

client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")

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

# ---------- 复用函数（精简自仪表板，保证独立运行） ----------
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

def get_stock_name(code: str) -> str:
    try:
        mapping = ak.stock_info_a_code_name()
        row = mapping[mapping["code"] == code]
        if not row.empty:
            return row.iloc[0]["name"]
    except Exception:
        pass
    return ""

def fetch_multi_source_news(symbol: str, max_per_source: int = 5) -> pd.DataFrame:
    all_news = []
    pure_code = symbol[-6:] if len(symbol) > 6 else symbol

    # ---- 东方财富 ----
    try:
        em_result, em_err = run_with_timeout(
            lambda: ak.stock_news_em(symbol=pure_code), 15.0
        )
        if em_err:
            print(f"  东方财富新闻: {em_err}")
        elif em_result is not None and not em_result.empty:
            em_df = em_result[["新闻标题", "新闻内容", "发布时间"]].head(max_per_source).copy()
            em_df["新闻内容"] = em_df["新闻内容"].str.replace(r"\s+", " ", regex=True)
            em_df.rename(columns={"新闻标题": "标题", "新闻内容": "内容", "发布时间": "时间"}, inplace=True)
            em_df["来源"] = "东方财富"
            em_df["分类"] = "财经门户"
            all_news.append(em_df)
    except Exception as e:
        print(f"  东方财富新闻异常: {e}")

    # ---- 巨潮资讯公告 ----
    try:
        today_str = date.today().strftime("%Y%m%d")
        notice_result, notice_err = run_with_timeout(
            lambda: ak.stock_notice_report(symbol="全部", date=today_str), 15.0
        )
        if notice_err:
            print(f"  公告获取: {notice_err}")
        elif notice_result is not None and not notice_result.empty:
            mask = notice_result["代码"].str.fullmatch(pure_code, na=False)
            notice_df = notice_result[mask].head(max_per_source).copy()
            if not notice_df.empty:
                notice_df = notice_df.rename(columns={"公告标题": "标题", "公告日期": "时间"})
                notice_df["内容"] = notice_df["标题"]
                notice_df["时间"] = pd.to_datetime(notice_df["时间"], errors="coerce")
                notice_df["来源"] = "巨潮资讯"
                notice_df["分类"] = "官方公告"
                all_news.append(notice_df[["标题", "内容", "时间", "来源", "分类"]])
    except Exception as e:
        print(f"  公告获取异常: {e}")

    # ---- 财联社电报 ----
    try:
        cls_result, cls_err = run_with_timeout(
            lambda: ak.stock_info_global_cls(symbol="全部"), 12.0
        )
        if cls_err:
            print(f"  财联社电报: {cls_err}")
        elif cls_result is not None and not cls_result.empty:
            df = cls_result
            stock_name = get_stock_name(pure_code)
            keywords = [pure_code]
            if stock_name:
                keywords.append(stock_name)
            pattern = "|".join(keywords)
            mask = df["标题"].str.contains(pattern, na=False) | df["内容"].str.contains(pattern, na=False)
            filtered = df[mask].head(max_per_source).copy()
            if not filtered.empty:
                filtered["内容"] = filtered["内容"].str.replace(r"\s+", " ", regex=True)
                filtered["时间"] = pd.to_datetime(
                    filtered["发布日期"].astype(str) + " " + filtered["发布时间"].astype(str), errors="coerce"
                )
                filtered["来源"] = "财联社"
                filtered["分类"] = "实时电报"
                filtered.rename(columns={"标题": "标题", "内容": "内容"}, inplace=True)
                all_news.append(filtered[["标题", "内容", "时间", "来源", "分类"]])
    except Exception as e:
        print(f"  财联社电报异常: {e}")

    if not all_news:
        print(f"  所有新闻源均无数据")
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

def analyze_single(text: str) -> dict:
    prompt = (
        "你是一位金融分析师。请分析以下财经新闻的情感倾向，"
        "用 JSON 格式回复：{\"sentiment\": \"positive/negative/neutral\", \"score\": 0-10之间的整数}。"
        f"新闻：{text}"
    )
    try:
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

def batch_analyze(texts, max_workers=5):
    results = [None] * len(texts)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_idx = {executor.submit(analyze_single, text): idx for idx, text in enumerate(texts)}
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                results[idx] = future.result()
            except Exception:
                results[idx] = {"sentiment": "neutral", "score": 5}
    return results

def save_to_db(symbol, news_df, sentiments):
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
        except Exception:
            pass
    conn.commit()
    conn.close()

def main():
    init_db()
    print(f"开始每日更新，自选股数量：{len(WATCHLIST)}")
    for code in WATCHLIST:
        symbol = auto_prefix(code)
        print(f"处理 {symbol} ({code}) ...")
        news_df = fetch_multi_source_news(symbol)
        if news_df.empty:
            print(f"  -> 无新闻，跳过")
            continue
        source_summary = news_df.groupby("来源").size().to_dict()
        print(f"  -> 获取 {len(news_df)} 条新闻: {source_summary}")
        texts = [f"{row['标题']}。{row['内容']}" for _, row in news_df.iterrows()]
        print(f"  开始情感分析 ({len(texts)} 条)...")
        sentiments = batch_analyze(texts)
        save_to_db(symbol, news_df, sentiments)
        print(f"  已保存 {len(sentiments)} 条记录")
    print("每日更新完成。")

if __name__ == "__main__":
    main()