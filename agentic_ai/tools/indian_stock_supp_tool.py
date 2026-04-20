from langchain_core.tools import tool
import yfinance as yf

# Optional mapping for popular stocks (can expand later)
INDIAN_STOCK_MAP = {
    "INFOSYS": "INFY.NS",
    "INFY": "INFY.NS",
    "RELIANCE": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "HDFCBANK": "HDFCBANK.NS",
    "ICICIBANK": "ICICIBANK.NS"
}

def normalize_symbol(symbol: str):
    """
    Convert user input into NSE/BSE compatible symbol
    """

    symbol = symbol.upper()

    # If already formatted
    if symbol.endswith(".NS") or symbol.endswith(".BO"):
        return symbol

    # If known mapping
    if symbol in INDIAN_STOCK_MAP:
        return INDIAN_STOCK_MAP[symbol]

    # Default → assume NSE
    return f"{symbol}.NS"


@tool
def get_indian_stock_price(symbol: str):
    """
    Fetch stock price for Indian stocks (NSE/BSE supported).
    Example: Infosys → INFY.NS
    """

    formatted_symbol = normalize_symbol(symbol)

    ticker = yf.Ticker(formatted_symbol)
    fast = ticker.fast_info

    current_price = fast.get("lastPrice")
    prev_close = fast.get("previousClose")

    return {
        "input_symbol": symbol,
        "formatted_symbol": formatted_symbol,
        "current_price": current_price,
        "previous_close": prev_close
    }

