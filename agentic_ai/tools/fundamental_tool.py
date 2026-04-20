from langchain_core.tools import tool
import yfinance as yf

@tool
def get_fundamentals(symbol: str):
    """Fetch fundamental data like PE ratio, Market Cap, and EPS for a given stock symbol."""
    
    ticker = yf.Ticker(symbol)
    info = ticker.info   # fundamentals come from here

    pe_ratio = info.get("trailingPE")
    market_cap = info.get("marketCap")
    eps = info.get("trailingEps")

    return {
        "symbol": symbol,
        "pe_ratio": pe_ratio,
        "market_cap": market_cap,
        "eps": eps
    }