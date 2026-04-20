from langchain_core.tools import tool
import yfinance as yf

@tool
def compare_stocks(symbols: list):
    """
    Compare multiple stocks based on price change percentage and provide a performance summary.
    Input should be a list of stock symbols.
    """

    results = []

    for symbol in symbols:
        ticker = yf.Ticker(symbol)
        fast = ticker.fast_info

        current_price = fast.get("lastPrice")
        prev_close = fast.get("previousClose")

        if current_price and prev_close:
            percent_change = ((current_price - prev_close) / prev_close) * 100
        else:
            percent_change = None

        results.append({
            "symbol": symbol,
            "current_price": current_price,
            "previous_close": prev_close,
            "percent_change": percent_change
        })

    sorted_stocks = sorted(
        results,
        key=lambda x: x["percent_change"] if x["percent_change"] is not None else -999,
        reverse=True
    )

    summary = {
        "best_performer": sorted_stocks[0]["symbol"] if sorted_stocks else None,
        "worst_performer": sorted_stocks[-1]["symbol"] if sorted_stocks else None
    }

    return {
        "comparison": results,
        "summary": summary
    }
