from langchain_core.tools import tool
import yfinance as yf
import matplotlib.pyplot as plt


@tool
def plot_stock_price(symbol: str, period_months: int = 1):
    """
    Plot stock price chart using yfinance
    """

    ticker = yf.Ticker(symbol)

    # ✅ FIX: convert int → yfinance string format
    period_map = {
        1: "1mo",
        3: "3mo",
        6: "6mo",
        12: "1y"
    }

    period = period_map.get(period_months, "1mo")

    data = ticker.history(period=period)

    if data.empty:
        return f"No data found for {symbol}"

    dates = data.index
    close_prices = data["Close"]

    plt.figure()
    plt.plot(dates, close_prices)

    plt.xlabel("Date")
    plt.ylabel("Close Price")
    plt.title(f"{symbol} Stock Price ({period})")

    plt.xticks(rotation=45)
    plt.tight_layout()

    file_path = f"{symbol}_chart.png"

    # ⚠️ IMPORTANT: save BEFORE show
    plt.savefig(file_path)
    plt.close()

    return {
        "type": "chart",
        "file": file_path,
        "message": f"Chart generated for {symbol}"
    }