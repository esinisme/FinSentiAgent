# src/news_scraper.py
import os
import datetime as dt
from typing import List, Dict, Optional

import requests
import pandas as pd

NEWS_API_ENDPOINT = "https://newsapi.org/v2/everything"

# 为常见/重点股票定义关键词模板
TICKER_KEYWORDS: Dict[str, str] = {
    "AAPL": "Apple OR iPhone OR Mac OR AAPL stock",
    "TSLA": "Tesla OR Elon Musk OR EV OR TSLA stock",
    "MSFT": "Microsoft OR Azure OR Windows OR MSFT stock",
    "NVDA": "Nvidia OR GPU OR AI chips OR NVDA stock",
    "AMZN": "Amazon OR AWS OR e-commerce OR AMZN stock",
    "GOOGL": "Google OR Alphabet OR YouTube OR GOOGL stock",
    "META": "Meta OR Facebook OR Instagram OR META stock",
    "BABA": "Alibaba OR AliExpress OR BABA stock",
    "0700.HK": "Tencent OR WeChat OR QQ OR 0700.HK",
}


def get_query_for_ticker(ticker: str, fallback: Optional[str] = None) -> str:
    """
    给定股票代码，返回用于 NewsAPI 的搜索关键词。
    - 如果 ticker 在 TICKER_KEYWORDS 中，返回模板
    - 否则，如果 fallback 不为空，用 fallback
    - 再否则，用 ticker 本身
    """
    t = ticker.upper().strip()
    if t in TICKER_KEYWORDS:
        return TICKER_KEYWORDS[t]

    if fallback and fallback.strip():
        return fallback.strip()

    return ticker


def fetch_news(
    query: str = "stock market",
    from_days_ago: int = 3,
    language: str = "en",
    page_size: int = 30,
) -> pd.DataFrame:
    """
    Fetch financial news using NewsAPI.
    If NEWS_API_KEY is not set, falls back to mock data.

    Returns:
        DataFrame with columns: ['title', 'source', 'published_at', 'url']
    """
    api_key = os.getenv("NEWS_API_KEY")
    if not api_key:
        print("[news_scraper] WARNING: NEWS_API_KEY not set, using mock data.")
        return _mock_news()

    from_date = (dt.datetime.utcnow() - dt.timedelta(days=from_days_ago)).strftime(
        "%Y-%m-%d"
    )

    params = {
        "q": query,
        "from": from_date,
        "language": language,
        "sortBy": "publishedAt",
        "pageSize": page_size,
        "apiKey": api_key,
    }

    print(f"[news_scraper] Fetching news with query: {query!r}, from: {from_date}")
    resp = requests.get(NEWS_API_ENDPOINT, params=params, timeout=10)
    resp.raise_for_status()
    data = resp.json()

    articles = data.get("articles", [])
    rows: List[Dict] = []
    for art in articles:
        rows.append(
            {
                "title": art.get("title", ""),
                "source": (art.get("source") or {}).get("name", ""),
                "published_at": art.get("publishedAt", ""),
                "url": art.get("url", ""),
            }
        )

    df = pd.DataFrame(rows)
    # drop empty titles
    df = df[df["title"].notna() & (df["title"] != "")]
    print(f"[news_scraper] Got {len(df)} articles")
    return df.reset_index(drop=True)


def _mock_news() -> pd.DataFrame:
    """Fallback data for local testing."""
    mock = [
        {
            "title": "Tech stocks rally as market shrugs off inflation worries",
            "source": "MockNews",
            "published_at": "2024-05-01T10:00:00Z",
            "url": "https://example.com/news1",
        },
        {
            "title": "Banking sector under pressure after weak earnings",
            "source": "MockNews",
            "published_at": "2024-05-01T11:00:00Z",
            "url": "https://example.com/news2",
        },
        {
            "title": "Global markets mixed ahead of Federal Reserve decision",
            "source": "MockNews",
            "published_at": "2024-05-01T12:00:00Z",
            "url": "https://example.com/news3",
        },
    ]
    print("[news_scraper] Using mock news data (no NEWS_API_KEY set)")
    return pd.DataFrame(mock)
