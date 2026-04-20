from langchain_core.tools import tool
import yfinance as yf
import matplotlib.pyplot as plt


@tool
def plot_stock_price(symbol: str , period_months:int):
    """
    Plot line chart of stock price (Date vs Close price)
    """

    ticker = yf.Ticker(symbol)

    # Get historical data (last 1 month)
    data = ticker.history(period=period)

    # Extract Date and Close
    dates = data.index
    close_prices = data["Close"]

    # Plot
    plt.figure()
    plt.plot(dates, close_prices)

    plt.xlabel("Date")
    plt.ylabel("Close Price")
    plt.title(f"{symbol} Stock Price (1 Month)")

    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.show()
    plt.savefig(f"{symbol}_chart.png")
    
    
    return f"Chart generated for {symbol} and saved at '{symbol}_chart.png'"


