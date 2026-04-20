from langchain_core.tools import tool
import yfinance as yf


@tool
def get_historical_data(symbol: str, period: str = "5d") -> list:
    """
    Fetch historical stock data (Open, High, Low, Close)

    Args:
        stock_name: Stock ticker (e.g., AAPL, TSLA, RELIANCE.NS)
        period: Time period (e.g., 5d, 1mo, 3mo, 6mo, 1y)

    Returns:
        List of OHLC data
    """

    ticker = yf.Ticker(symbol)
    hist = ticker.history(period=period)

    result = []

    for date, row in hist.iterrows():
        result.append({
            "date": str(date.date()),
            "open": float(row["Open"]),
            "high": float(row["High"]),
            "low": float(row["Low"]),
            "close": float(row["Close"])
        })

    return result