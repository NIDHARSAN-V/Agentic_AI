from langchain_core.tools import tool
import yfinance as yf

@tool
def get_stock_news(symbol: str):
    """
    Fetch latest stock-related news including headline, source, and summary.
    """

    ticker = yf.Ticker(symbol)
    news = ticker.news

    results = []

    for article in news[:5]:
        content = article.get("content", {})

        title = content.get("title")
        summary = content.get("summary")

        provider = content.get("provider", {})
        source = provider.get("displayName")

        link_data = content.get("canonicalUrl", {})
        link = link_data.get("url")

        results.append({
            "title": title,
            "source": source,
            "summary": summary,
            "link": link
        })

    return {
        "symbol": symbol,
        "news": results
    }
