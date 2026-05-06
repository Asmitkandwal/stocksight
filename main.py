from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import yfinance as yf
import pandas as pd
import numpy as np
from textblob import TextBlob
from datetime import datetime, timedelta
import time

app = FastAPI(title="StockSight API v4")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ──────────────────────────────────────────────────────────────────────────────
# In-memory cache  { key -> {ts, data} }  — expires after CACHE_TTL seconds
# ──────────────────────────────────────────────────────────────────────────────
_cache: dict = {}
CACHE_TTL = 300  # 5 minutes

def cache_get(key):
    e = _cache.get(key)
    return e["data"] if e and time.time() - e["ts"] < CACHE_TTL else None

def cache_set(key, data):
    _cache[key] = {"ts": time.time(), "data": data}


VALID_PERIODS = {"1mo", "3mo", "6mo", "1y", "2y"}
PERIOD_DAYS   = {"1mo": 30, "3mo": 90, "6mo": 182, "1y": 365, "2y": 730}

# Max data points we send to the frontend per period.
# Keeps the browser fast — 2Y history has ~500 trading days which is too many
# for 6 simultaneous chart datasets. We thin by taking every Nth row.
MAX_CHART_POINTS = {"1mo": 30, "3mo": 65, "6mo": 130, "1y": 200, "2y": 260}


def thin_series(rows: list, period: str) -> list:
    """Return at most MAX_CHART_POINTS[period] evenly-spaced rows."""
    limit = MAX_CHART_POINTS.get(period, 200)
    if len(rows) <= limit:
        return rows
    step = len(rows) / limit
    return [rows[int(i * step)] for i in range(limit)]


# ──────────────────────────────────────────────────────────────────────────────
# HELPER: fetch & clean OHLCV from yfinance
# ──────────────────────────────────────────────────────────────────────────────
def fetch_ohlcv(ticker: str, period: str) -> pd.DataFrame:
    df = yf.Ticker(ticker).history(period=period)
    if df is None or df.empty:
        raise HTTPException(404, f"No data found for '{ticker}'.")
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().reset_index()
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
    return df.sort_values("Date").reset_index(drop=True)


# ──────────────────────────────────────────────────────────────────────────────
# HELPER: moving average — returns None until enough data
# ──────────────────────────────────────────────────────────────────────────────
def moving_average(prices: list, window: int) -> list:
    out = []
    for i in range(len(prices)):
        if i < window - 1:
            out.append(None)
        else:
            out.append(round(sum(prices[i - window + 1: i + 1]) / window, 2))
    return out


# ──────────────────────────────────────────────────────────────────────────────
# HELPER: RSI (Relative Strength Index, 14-day)
# RSI > 70 → overbought (likely to fall), RSI < 30 → oversold (likely to rise)
# ──────────────────────────────────────────────────────────────────────────────
def compute_rsi(closes: np.ndarray, period: int = 14) -> list:
    deltas = np.diff(closes)
    gains  = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)

    out = [None] * len(closes)
    for i in range(period, len(closes)):
        avg_gain = gains[i - period: i].mean()
        avg_loss = losses[i - period: i].mean()
        if avg_loss == 0:
            out[i] = 100.0
        else:
            rs     = avg_gain / avg_loss
            out[i] = round(100 - (100 / (1 + rs)), 2)
    return out


# ──────────────────────────────────────────────────────────────────────────────
# HELPER: MACD (12-day EMA − 26-day EMA) + 9-day signal line
# Crossover of MACD above signal → bullish; below → bearish
# ──────────────────────────────────────────────────────────────────────────────
def compute_macd(closes: np.ndarray):
    s = pd.Series(closes)
    ema12    = s.ewm(span=12, adjust=False).mean()
    ema26    = s.ewm(span=26, adjust=False).mean()
    macd_line= ema12 - ema26
    signal   = macd_line.ewm(span=9, adjust=False).mean()
    histogram= macd_line - signal

    def clean(series):
        return [round(float(v), 4) if not np.isnan(v) else None for v in series]

    return clean(macd_line), clean(signal), clean(histogram)


# ──────────────────────────────────────────────────────────────────────────────
# HELPER: realistic prediction using GBM-inspired simulation
#
# How it works:
#   1. Measure the stock's recent average daily return (drift) and daily
#      volatility (sigma) from the last 30 trading days.
#   2. Cap drift at ±1.5 %/day so strongly trending stocks don't rocket/crash.
#   3. Each simulated day = drift + realistic random noise drawn from a normal
#      distribution scaled by the stock's own historical volatility.
#      This produces natural zigzag up-and-down movement in the direction
#      of the trend — exactly like real stock charts look.
#   4. Confidence bands = cumulative ±1σ widening over time.
#      Upper/lower show the plausible range, not just the central path.
#
# The key difference from previous version:
#   noise was ±0.003 flat — too small, looked like a ruler.
#   Now noise = sigma_daily * randn, so a volatile stock (TSLA ~3%/day)
#   gets big zigzags and a stable stock (KO ~0.5%/day) gets small ones.
# ──────────────────────────────────────────────────────────────────────────────
def predict_with_confidence(closes: np.ndarray, days_ahead: int):
    window = min(30, len(closes))
    recent = closes[-window:]

    # Daily log returns → better statistical properties than simple returns
    log_returns   = np.diff(np.log(recent))
    drift         = float(np.mean(log_returns))   # avg daily move in log space
    sigma_daily   = float(np.std(log_returns))    # daily volatility

    # Cap drift: no stock sustains >1.5 %/day for weeks
    drift = float(np.clip(drift, -0.015, 0.015))

    # Ensure minimum volatility so flat stocks still show some movement
    sigma_daily = max(sigma_daily, 0.005)   # at least 0.5 %/day

    last_price = float(recent[-1])
    rng        = np.random.default_rng(seed=42)   # fixed seed = reproducible

    preds = []
    price = last_price
    for _ in range(days_ahead):
        # GBM step: price * exp(drift + random_shock)
        # random_shock is drawn from N(0, sigma) — gives natural zigzag
        shock = rng.normal(0, sigma_daily)
        price = price * np.exp(drift + shock)
        preds.append(price)

    preds = np.array(preds)
    preds = np.clip(preds, 0, None)

    # Confidence bands: widen proportionally to √t (standard financial math)
    # At day 1 band is ±1σ, at day 30 it's ±√30 × σ
    t           = np.arange(1, days_ahead + 1)
    sigma_dollar = sigma_daily * last_price           # convert to dollar volatility
    widening    = np.sqrt(t)                          # uncertainty grows with √time
    upper = np.clip(preds + sigma_dollar * widening, 0, None)
    lower = np.clip(preds - sigma_dollar * widening, 0, None)

    return preds, upper, lower


# ──────────────────────────────────────────────────────────────────────────────
# HELPER: backtest — simulate the model on past data and score it
# Walk-forward: for each point in the last `test_days`, predict 1 day ahead
# using only data available up to that point, then compare to reality.
# Returns MAE, RMSE, hit-rate (did direction match?), and per-day detail.
# ──────────────────────────────────────────────────────────────────────────────
def run_backtest(closes: np.ndarray, dates: list, test_days: int = 30):
    results = []
    for i in range(test_days):
        idx     = len(closes) - test_days + i          # index of the day we're predicting
        train   = closes[:idx]                          # only data available before that day
        if len(train) < 20:
            continue
        pred1, _, _ = predict_with_confidence(train, 1)
        actual      = float(closes[idx])
        predicted   = float(pred1[0])
        error       = predicted - actual
        pct_err     = (error / actual) * 100
        direction_ok= (actual > float(closes[idx - 1])) == (predicted > float(train[-1]))
        results.append({
            "date":         dates[idx].strftime("%Y-%m-%d"),
            "actual":       round(actual,    2),
            "predicted":    round(predicted, 2),
            "error":        round(error,     2),
            "pct_error":    round(pct_err,   2),
            "direction_ok": direction_ok,
        })

    if not results:
        return {"mae": None, "rmse": None, "hit_rate": None, "details": []}

    errors    = [abs(r["error"]) for r in results]
    sq_errors = [r["error"] ** 2 for r in results]
    hits      = sum(1 for r in results if r["direction_ok"])

    return {
        "mae":      round(sum(errors) / len(errors), 2),
        "rmse":     round((sum(sq_errors) / len(sq_errors)) ** 0.5, 2),
        "hit_rate": round(hits / len(results) * 100, 1),
        "details":  results,
    }


# ──────────────────────────────────────────────────────────────────────────────
# HELPER: sentiment scoring from news headlines using TextBlob
# Polarity: -1 (very negative) → +1 (very positive)
# ──────────────────────────────────────────────────────────────────────────────
def score_sentiment(articles: list) -> dict:
    if not articles:
        return {"score": 0, "label": "Neutral", "count": 0}

    scores = []
    for a in articles:
        title = a.get("title", "")
        if title:
            blob = TextBlob(title)
            scores.append(blob.sentiment.polarity)

    if not scores:
        return {"score": 0, "label": "Neutral", "count": 0}

    avg = sum(scores) / len(scores)
    label = "Bullish 🟢" if avg > 0.05 else "Bearish 🔴" if avg < -0.05 else "Neutral ⚪"
    return {"score": round(avg, 3), "label": label, "count": len(scores)}


# ══════════════════════════════════════════════════════════════════════════════
# ENDPOINT: /predict
# GET /predict?ticker=AAPL&days=30&period=6mo
# ══════════════════════════════════════════════════════════════════════════════
@app.get("/predict")
def predict(
    ticker: str,
    days:   int = Query(default=7,     description="7 / 15 / 30"),
    period: str = Query(default="6mo", description="1mo 3mo 6mo 1y 2y"),
):
    if days not in (7, 15, 30):
        raise HTTPException(400, "days must be 7, 15, or 30")
    if period not in VALID_PERIODS:
        raise HTTPException(400, f"period must be one of {VALID_PERIODS}")

    ticker    = ticker.upper().strip()
    cache_key = f"predict:{ticker}:{days}:{period}"
    if (hit := cache_get(cache_key)):
        return hit

    try:
        # Fetch enough history for MA-100 to have data.
        # 1mo/3mo don't have 100 trading days, so we always fetch at least 1y.
        # 1y and 2y fetch their full period directly.
        fetch_period = period if period in ("1y", "2y") else "1y"
        df_full      = fetch_ohlcv(ticker, fetch_period)
        cutoff       = df_full["Date"].max() - timedelta(days=PERIOD_DAYS[period])
        df           = df_full[df_full["Date"] >= cutoff].reset_index(drop=True)
        if df.empty:
            raise HTTPException(404, f"Not enough data for '{ticker}' / '{period}'")

        closes    = df["Close"].values
        dates     = df["Date"].tolist()
        last_date = dates[-1]

        # Historical line data — thinned to MAX_CHART_POINTS for browser performance
        historical_full = [
            {"date": d.strftime("%Y-%m-%d"), "price": round(float(c), 2)}
            for d, c in zip(dates, closes)
        ]
        historical = thin_series(historical_full, period)

        # OHLC for candlestick — also thinned (candlestick bars are expensive to render)
        ohlc_full = [
            {"date": r["Date"].strftime("%Y-%m-%d"),
             "open": round(float(r["Open"]), 2), "high": round(float(r["High"]), 2),
             "low":  round(float(r["Low"]),  2), "close": round(float(r["Close"]),2)}
            for _, r in df.iterrows()
        ]
        ohlc = thin_series(ohlc_full, period)

        # Predictions + confidence
        preds, upper_arr, lower_arr = predict_with_confidence(closes, days)
        predicted = confidence_upper = confidence_lower = []
        predicted        = [{"date": (last_date + timedelta(days=i+1)).strftime("%Y-%m-%d"),
                              "price": round(float(preds[i]), 2)} for i in range(days)]
        confidence_upper = [{"date": (last_date + timedelta(days=i+1)).strftime("%Y-%m-%d"),
                              "price": round(float(upper_arr[i]), 2)} for i in range(days)]
        confidence_lower = [{"date": (last_date + timedelta(days=i+1)).strftime("%Y-%m-%d"),
                              "price": round(float(lower_arr[i]), 2)} for i in range(days)]

        # Moving averages (trimmed from full 1y history, then thinned to match historical)
        full_closes = [round(float(c), 2) for c in df_full["Close"].values]
        si          = len(df_full) - len(df)
        ma50_full   = moving_average(full_closes, 50)[si:]
        ma100_full  = moving_average(full_closes, 100)[si:]

        # Build thinning indices based on the ACTUAL length of MA arrays
        # (must match historical length exactly so chart datasets align)
        limit    = MAX_CHART_POINTS.get(period, 200)
        ma_len   = len(ma50_full)
        if ma_len > limit:
            ma_step    = ma_len / limit
            ma_indices = [int(i * ma_step) for i in range(limit)]
            # Guard: clamp indices to valid range in case of rounding
            ma_indices = [min(idx, ma_len - 1) for idx in ma_indices]
            ma50  = [ma50_full[i]  for i in ma_indices]
            ma100 = [ma100_full[i] for i in ma_indices]
        else:
            ma50, ma100 = ma50_full, ma100_full

        # Technical indicators — thinned to match the thinned historical length
        rsi_full                                    = compute_rsi(closes)
        macd_line_full, macd_signal_full, macd_hist_full = compute_macd(closes)

        ind_len = len(rsi_full)   # same length as closes / historical_full
        if ind_len > limit:
            ind_step    = ind_len / limit
            ind_indices = [min(int(i * ind_step), ind_len - 1) for i in range(limit)]
            rsi         = [rsi_full[i]        for i in ind_indices]
            macd_line   = [macd_line_full[i]  for i in ind_indices]
            macd_signal = [macd_signal_full[i] for i in ind_indices]
            macd_hist   = [macd_hist_full[i]  for i in ind_indices]
        else:
            rsi, macd_line, macd_signal, macd_hist = (
                rsi_full, macd_line_full, macd_signal_full, macd_hist_full
            )

        # Backtest (uses full 1y history so the 30-day test window is always valid)
        full_closes_arr  = df_full["Close"].values
        full_dates_list  = df_full["Date"].tolist()
        backtest         = run_backtest(full_closes_arr, full_dates_list, test_days=30)

        # Summary — use rsi_full (unthinned) to get accurate last RSI value
        current  = float(closes[-1])
        forecast = float(preds[-1])
        trend    = "UP" if len(closes) > 8 and closes[-1] > closes[-8] else "DOWN"
        rsi_now  = next((v for v in reversed(rsi_full) if v is not None), None)
        summary  = {
            "current_price":  round(current, 2),
            "forecast_price": round(forecast, 2),
            "pct_change":     round((forecast - current) / current * 100, 2),
            "trend":          trend,
            "period_high":    round(float(closes.max()), 2),
            "period_low":     round(float(closes.min()), 2),
            "rsi":            rsi_now,
            "rsi_signal":     "Overbought" if rsi_now and rsi_now > 70
                              else "Oversold" if rsi_now and rsi_now < 30
                              else "Neutral",
        }

        result = {
            "ticker": ticker, "days": days, "period": period,
            "summary":          summary,
            "historical":       historical,
            "ohlc":             ohlc,
            "predicted":        predicted,
            "confidence_upper": confidence_upper,
            "confidence_lower": confidence_lower,
            "moving_avg_50":    ma50,
            "moving_avg_100":   ma100,
            "rsi":              rsi,
            "macd":             {"line": macd_line, "signal": macd_signal, "histogram": macd_hist},
            "backtest":         backtest,
        }

        cache_set(cache_key, result)
        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, str(e))


# ══════════════════════════════════════════════════════════════════════════════
# ENDPOINT: /compare
# GET /compare?tickers=AAPL,TSLA,GOOGL&period=6mo
# ══════════════════════════════════════════════════════════════════════════════
@app.get("/compare")
def compare(
    tickers: str = Query(description="Comma-separated, max 4"),
    period:  str = Query(default="6mo"),
):
    if period not in VALID_PERIODS:
        raise HTTPException(400, f"period must be one of {VALID_PERIODS}")

    ticker_list = [t.strip().upper() for t in tickers.split(",") if t.strip()][:4]
    if not ticker_list:
        raise HTTPException(400, "Provide at least one ticker")

    cache_key = f"compare:{','.join(ticker_list)}:{period}"
    if (hit := cache_get(cache_key)):
        return hit

    data = {}
    for t in ticker_list:
        try:
            df = fetch_ohlcv(t, period)
            data[t] = [
                {"date": r["Date"].strftime("%Y-%m-%d"), "price": round(float(r["Close"]), 2)}
                for _, r in df.iterrows()
            ]
        except HTTPException:
            data[t] = []

    payload = {"tickers": ticker_list, "period": period, "data": data}
    cache_set(cache_key, payload)
    return payload


# ══════════════════════════════════════════════════════════════════════════════
# ENDPOINT: /news  — headlines + sentiment scoring
# GET /news?ticker=AAPL
# ══════════════════════════════════════════════════════════════════════════════
@app.get("/news")
def news(ticker: str):
    ticker    = ticker.upper().strip()
    cache_key = f"news:{ticker}"
    if (hit := cache_get(cache_key)):
        return hit

    try:
        raw      = yf.Ticker(ticker).news or []
        articles = []
        for item in raw[:10]:
            content  = item.get("content", item)
            title    = content.get("title", item.get("title", ""))
            canon    = content.get("canonicalUrl") or {}
            url      = (canon.get("url", "") if isinstance(canon, dict) else str(canon)) or item.get("link", "")
            pub      = content.get("pubDate", "") or item.get("providerPublishTime", "")
            provider = content.get("provider") or {}
            source   = (provider.get("displayName", "") if isinstance(provider, dict) else str(provider)) \
                       or item.get("publisher", "")
            if title:
                articles.append({"title": title, "url": url, "published": str(pub), "source": source})

        # Score sentiment across all headlines
        sentiment = score_sentiment(articles)
        payload   = {"ticker": ticker, "articles": articles, "sentiment": sentiment}
        cache_set(cache_key, payload)
        return payload

    except Exception as e:
        raise HTTPException(500, str(e))


# ══════════════════════════════════════════════════════════════════════════════
# ENDPOINT: /portfolio  — calculate P&L for a list of holdings
# POST body: [{"ticker":"AAPL","shares":10,"avg_cost":150}, ...]
# ══════════════════════════════════════════════════════════════════════════════
from fastapi import Body

@app.post("/portfolio")
def portfolio(holdings: list = Body(...)):
    """
    Accepts a list of holdings and returns live price + P&L for each.
    No database — client sends holdings each time (stored in localStorage).
    """
    results    = []
    total_cost = 0.0
    total_val  = 0.0

    for h in holdings:
        ticker   = h.get("ticker", "").upper().strip()
        shares   = float(h.get("shares", 0))
        avg_cost = float(h.get("avg_cost", 0))
        if not ticker or shares <= 0 or avg_cost <= 0:
            continue
        try:
            df    = fetch_ohlcv(ticker, "5d")
            price = float(df["Close"].iloc[-1])
        except Exception:
            price = avg_cost   # fallback if ticker fetch fails

        cost    = shares * avg_cost
        value   = shares * price
        pl      = value - cost
        pl_pct  = (pl / cost * 100) if cost else 0

        results.append({
            "ticker":    ticker,
            "shares":    shares,
            "avg_cost":  round(avg_cost, 2),
            "price":     round(price,    2),
            "cost":      round(cost,     2),
            "value":     round(value,    2),
            "pl":        round(pl,       2),
            "pl_pct":    round(pl_pct,   2),
        })
        total_cost += cost
        total_val  += value

    total_pl  = total_val - total_cost
    return {
        "holdings":   results,
        "total_cost": round(total_cost, 2),
        "total_value": round(total_val, 2),
        "total_pl":    round(total_pl,  2),
        "total_pl_pct": round((total_pl / total_cost * 100) if total_cost else 0, 2),
    }


app.mount("/", StaticFiles(directory="static", html=True), name="static")

# ──────────────────────────────────────────────────────────────────────────────
# Entry point — reads PORT from environment (Render sets this automatically)
# Locally defaults to port 8000
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    import os
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)