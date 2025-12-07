# src/dashboard.py
import streamlit as st
import pandas as pd

from news_scraper import fetch_news, get_query_for_ticker
from sentiment import analyze_news_titles
from risk_model import (
    fetch_price_history,
    compute_volatility,
    compute_negative_sentiment_ratio,
    compute_risk_score,
    generate_risk_summary,
)

# ========= 缓存层（重点：缓存 yfinance & NewsAPI 调用） =========

@st.cache_data(ttl=600)
def get_price_data_cached(ticker: str):
    """
    缓存价格数据 600 秒（10 分钟）。
    内部仍然调用 fetch_price_history，保持 mock 逻辑不变。
    返回值: (price_df, used_mock_price)
    """
    print(f"[cache] get_price_data_cached({ticker})")
    return fetch_price_history(ticker=ticker, period="14d", interval="1h")


@st.cache_data(ttl=600)
def get_news_cached(query: str, days: int):
    """
    缓存新闻数据 600 秒（10 分钟）。
    防止 NewsAPI 被频繁调用导致限流。
    """
    print(f"[cache] get_news_cached(query={query}, days={days})")
    return fetch_news(query=query, from_days_ago=days)


# ====================== 主应用 ======================

def main():
    st.set_page_config(page_title="FinSentAgent", layout="wide")
    st.title("FinSentAgent: Financial Sentiment & Risk Dashboard")

    # Sidebar
    st.sidebar.header("Settings")
    ticker = st.sidebar.text_input("Ticker (e.g., AAPL, TSLA, 0700.HK)", value="AAPL")

    st.sidebar.markdown(
        "可选：为这支股票手动指定新闻关键词（如果为空，则自动根据股票代码选择）"
    )
    news_query = st.sidebar.text_input("Custom news keyword (optional)", value="")

    days = st.sidebar.slider("News lookback days", min_value=1, max_value=7, value=3)
    run_button = st.sidebar.button("Run Analysis")

    if not run_button:
        st.info("👈 在左侧设置参数，然后点击 **Run Analysis** 运行分析。")
        return

    # -------- 1. 决定用于抓新闻的 query --------
    final_query = get_query_for_ticker(ticker=ticker, fallback=news_query or None)
    st.sidebar.markdown(f"**Using news query:** `{final_query}`")

    # -------- 2. 抓新闻（走缓存） --------
    with st.spinner("Fetching news..."):
        news_df = get_news_cached(query=final_query, days=days)
    if news_df.empty:
        st.warning("No news found for the given query and date range.")
        return

    # -------- 3. 情绪分析 --------
    with st.spinner("Analyzing sentiment with FinBERT... (first run may take longer)"):
        sent_df = analyze_news_titles(news_df)

    # -------- 4. 拉取价格（走缓存）并计算波动率 --------
    with st.spinner("Fetching price data..."):
        price_df, used_mock = get_price_data_cached(ticker)

    if used_mock:
        st.warning(
            "Price data is temporarily unavailable from Yahoo Finance. "
            "A simulated price series is used **for demo purposes only**."
        )

    volatility = compute_volatility(price_df)

    # -------- 5. 计算风险评分 --------
    neg_ratio = compute_negative_sentiment_ratio(sent_df)
    risk_score = compute_risk_score(neg_ratio, volatility)

    # -------- 6. 生成风险说明文本 --------
    top_neg_titles = sent_df[sent_df["pred_label"] == "negative"]["title"].tolist()
    summary_text = generate_risk_summary(
        ticker=ticker,
        negative_ratio=neg_ratio,
        volatility=volatility,
        risk_score=risk_score,
        top_negative_titles=top_neg_titles,
        used_mock_price=used_mock,
    )

    # ===== 页面布局 =====
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("News & Sentiment")
        st.dataframe(
            sent_df[
                [
                    "title",
                    "source",
                    "published_at",
                    "pred_label",
                    "positive",
                    "neutral",
                    "negative",
                ]
            ],
            width="stretch",  # 替代 use_container_width
        )

    with col2:
        st.subheader("Risk Overview")
        st.metric("Risk Score (0–100)", f"{risk_score:.1f}")
        st.metric("Negative News Ratio", f"{neg_ratio:.2f}")
        st.metric("Short-term Volatility", f"{volatility:.2f}%")

        st.subheader("Risk Commentary")
        st.write(summary_text)

    # 情绪分布图
    st.subheader("Sentiment Distribution")
    dist = (
        sent_df["pred_label"]
        .value_counts(normalize=False)
        .rename_axis("label")
        .reset_index(name="count")
    )
    st.bar_chart(data=dist.set_index("label"))

    st.caption(
        "Note: This is a research/educational prototype, not investment advice."
    )


if __name__ == "__main__":
    main()
