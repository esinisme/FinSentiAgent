# src/risk_model.py
from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf
from typing import List, Tuple


def _mock_price_history(ticker: str, n: int = 100) -> pd.DataFrame:
    """
    当 yfinance 被限流或拉不到数据时，用一个简单的随机价格序列做演示。
    
    - 这是纯演示用，不代表真实市场数据
    - 在界面和说明中会明确标注为“模拟价格数据”
    """
    print(f"[risk_model] Using MOCK price data for {ticker} (yfinance rate limited or no data).")

    rng = np.random.default_rng(seed=42)  # 固定 seed，方便结果可复现
    dates = pd.date_range(end=pd.Timestamp.today(), periods=n, freq="H")

    # 构造一个围绕 0 的随机收益率序列
    returns = rng.normal(loc=0.0001, scale=0.005, size=n)
    price = 100 * (1 + pd.Series(returns)).cumprod()

    df = pd.DataFrame({"date": dates, "Close": price})
    return df


def fetch_price_history(
    ticker: str,
    period: str = "14d",
    interval: str = "1h",
) -> Tuple[pd.DataFrame, bool]:
    """
    尝试用 yfinance 拉取真实价格数据。
    如果失败（被限流或返回空），回退到模拟价格序列。

    Returns:
        (price_df, used_mock_price)
        - price_df: 包含 ['date', 'Close'] 的 DataFrame
        - used_mock_price: True 表示使用了模拟价格数据
    """
    try:
        df = yf.download(ticker, period=period, interval=interval, progress=False)
    except Exception as e:
        print(f"[risk_model] Error downloading price data for {ticker}: {e}")
        return _mock_price_history(ticker), True

    if df is None or df.empty:
        print(f"[risk_model] No price data for {ticker}, fallback to mock series.")
        return _mock_price_history(ticker), True

    df = df.reset_index()
    if "Date" in df.columns:
        df.rename(columns={"Date": "date"}, inplace=True)
    elif "Datetime" in df.columns:
        df.rename(columns={"Datetime": "date"}, inplace=True)

    return df, False


def compute_volatility(
    price_df: pd.DataFrame,
    window: int = 48,
) -> float:
    """
    计算短期价格波动率（百分比形式）。

    逻辑：
        1. 根据收盘价计算简单收益率：return_t = Close_t / Close_{t-1} - 1
        2. 取最后 window 条收益率
        3. 计算标准差 std
        4. 返回 std * 100（即 % 波动率）
    """
    if price_df.empty or "Close" not in price_df.columns:
        return 0.0

    df = price_df.copy()
    df["return"] = df["Close"].pct_change()

    returns = df["return"].dropna()
    if returns.empty:
        return 0.0

    recent = returns.tail(window)
    if recent.empty:
        return 0.0

    vol = float(recent.std() * 100.0)  # 转为百分比
    return vol


def compute_negative_sentiment_ratio(sent_df: pd.DataFrame) -> float:
    """
    计算负面新闻占比 = negative / total
    """
    if sent_df.empty:
        return 0.0

    neg_count = (sent_df["pred_label"] == "negative").sum()
    total = len(sent_df)

    return float(neg_count) / total if total > 0 else 0.0


def compute_risk_score(
    negative_ratio: float,
    volatility: float,
    alpha: float = 0.6,
    beta: float = 0.4,
    vol_ref: float = 1.0,
) -> float:
    """
    将情绪 & 波动率组合成 0–100 的风险评分。

    参数含义：
        negative_ratio: 负面新闻比例，范围 [0, 1]
        volatility: 短期波动率（百分比），例如 1.2 表示 1.2%
        vol_ref: 参照波动率（百分比），例如 1.0 表示 1%

    计算：
        vol_scaled = min(volatility / vol_ref, 1.0)
        raw_score = alpha * negative_ratio + beta * vol_scaled
        risk_score = raw_score * 100
    """
    # 将波动率缩放到 [0,1]，超过参照值就截断
    vol_scaled = min(volatility / vol_ref, 1.0)

    raw_score = alpha * negative_ratio + beta * vol_scaled  # 0~1
    risk_score = raw_score * 100.0                          # 映射到 0~100

    return float(np.round(risk_score, 1))


def generate_risk_summary(
    ticker: str,
    negative_ratio: float,
    volatility: float,
    risk_score: float,
    top_negative_titles: List[str],
    used_mock_price: bool,
) -> str:
    """
    风险说明文本。

    - 如果 used_mock_price=True，会在文案中明确说明当前价格为“模拟数据”
    - volatility 以百分比形式展示，例如 1.23 表示 1.23%
    """
    if risk_score >= 60:
        level = "偏高"
    elif risk_score >= 30:
        level = "中等"
    else:
        level = "较低"

    summary = (
        f"当前标的 {ticker} 的综合风险评分为 {risk_score:.1f}（{level}）。"
        f"近期负面新闻占比约为 {negative_ratio:.2f}，"
        f"短期价格波动率约为 {volatility:.2f}%。"
    )

    if used_mock_price:
        summary += " 由于实时行情数据暂不可用，本次评估中的价格序列为模拟数据，仅用于演示整体流程，不代表真实市场波动。"
    else:
        summary += " 价格数据来源于 Yahoo Finance 的历史行情。"

    if top_negative_titles:
        summary += " 部分具有代表性的负面新闻包括：" + "；".join(top_negative_titles[:3]) + "。"

    summary += " 本分析为自动生成，仅供学习与研究参考，不构成任何投资建议。"

    return summary
