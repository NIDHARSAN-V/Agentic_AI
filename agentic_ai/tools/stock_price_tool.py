from langchain_core.tools import tool
import yfinance as yf

@tool
def get_stock_price(symbol: str):
    """Fetch the current stock price like latest price and previous close for a given symbol."""
    
    ticker = yf.Ticker(symbol)

    fast = ticker.fast_info
    current_price = fast.get("lastPrice")
    prev_close = fast.get("previousClose")

    return {
        "symbol": symbol,
        "current_price": current_price,
        "previous_close": prev_close
    }