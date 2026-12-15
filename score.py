#!/usr/bin/env python3
"""Technical-only stock scoring. Pure standard library, no installs needed.

Each model returns a signal from -100 (strong sell) to +100 (strong buy).
The final score is the weighted average of the models that have enough data.

Usage:
  python score.py          live run (needs env var TWELVEDATA_API_KEY)
  python score.py --demo   simulated prices, no key needed (for testing)

This is a screening tool, not financial advice. Indicators describe past
price behaviour and do not predict future returns.
"""
import csv, json, math, os, random, sys, time
import urllib.parse, urllib.request
from datetime import datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
API = "https://api.twelvedata.com/time_series"


# ---------- data ----------
def fetch_prices(symbol, exchange, key, bars):
    params = {"symbol": symbol, "interval": "1day", "outputsize": bars,
              "apikey": key}
    if exchange:
        params["mic_code"] = exchange
    url = API + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=30) as r:
        data = json.load(r)
    if data.get("status") == "error" or "values" not in data:
        raise RuntimeError(data.get("message", "no data returned"))
    rows = sorted(data["values"], key=lambda v: v["datetime"])
    return [v["datetime"] for v in rows], [float(v["close"]) for v in rows]


def demo_prices(symbol, bars):
    rng = random.Random(symbol)
    drift, vol = rng.uniform(-0.0004, 0.0008), rng.uniform(0.008, 0.025)
    p, closes = 100.0, []
    for _ in range(bars):
        p *= math.exp(drift + vol * rng.gauss(0, 1))
        closes.append(p)
    end = datetime.now(timezone.utc).date()
    dates = [(end - timedelta(days=bars - 1 - i)).isoformat() for i in range(bars)]
    return dates, closes


# ---------- indicators ----------
def sma(c, n):
    return sum(c[-n:]) / n


def stdev(xs):
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def rsi(c, n=14):
    gains = losses = 0.0
    for i in range(1, n + 1):
        d = c[i] - c[i - 1]
        gains += max(d, 0)
        losses += max(-d, 0)
    avg_g, avg_l = gains / n, losses / n
    for i in range(n + 1, len(c)):
        d = c[i] - c[i - 1]
        avg_g = (avg_g * (n - 1) + max(d, 0)) / n
        avg_l = (avg_l * (n - 1) + max(-d, 0)) / n
    if avg_l == 0:
        return 100.0
    return 100 - 100 / (1 + avg_g / avg_l)


def squash(x):
    """Map any number smoothly onto -100..+100."""
    return 100 * math.tanh(x)


# ---------- models ----------
def trend(c):
    """Price vs 50/200-day averages, and 50-day vs 200-day."""
    if len(c) < 200:
        return None
    p, s50, s200 = c[-1], sma(c, 50), sma(c, 200)
    parts = [(p / s200 - 1) / 0.10, (p / s50 - 1) / 0.05, (s50 / s200 - 1) / 0.05]
    return squash(sum(parts) / len(parts))


def momentum(c):
    """6-month return and 12-month return excluding the latest month."""
    if len(c) < 253:
        return None
    r6 = c[-1] / c[-127] - 1
    r12_1 = c[-22] / c[-253] - 1
    return squash((r6 / 0.20 + r12_1 / 0.30) / 2)


def mean_reversion(c):
    """Contrarian: overbought (high RSI, above Bollinger band) is negative."""
    if len(c) < 40:
        return None
    window = c[-20:]
    sd = stdev(window)
    z = (c[-1] - sum(window) / 20) / sd if sd > 0 else 0
    parts = [-z / 2, (50 - rsi(c)) / 25]
    return squash(sum(parts) / len(parts))


def risk(c):
    """Lower recent volatility scores higher (annualised, last 60 days)."""
    if len(c) < 61:
        return None
    rets = [math.log(c[i] / c[i - 1]) for i in range(len(c) - 60, len(c))]
    vol = stdev(rets) * math.sqrt(252)
    return squash((0.25 - vol) / 0.15)


MODELS = {"trend": trend, "momentum": momentum,
          "mean_reversion": mean_reversion, "risk": risk}


# ---------- scoring ----------
def score_stock(closes, cfg):
    signals = {name: fn(closes) for name, fn in MODELS.items()}
    avail = {k: v for k, v in signals.items() if v is not None}
    if not avail:
        return None
    wsum = sum(cfg["weights"][k] for k in avail)
    final = sum(cfg["weights"][k] * v for k, v in avail.items()) / wsum
    label = ("BUY" if final >= cfg["buy_above"]
             else "SELL" if final <= cfg["sell_below"] else "HOLD")
    flags = []
    if len(avail) < len(MODELS):
        flags.append(f"only {len(avail)}/{len(MODELS)} models")
    if max(avail.values()) - min(avail.values()) >= 100:
        flags.append("models disagree")
    return {"score": round(final, 1), "label": label,
            "signals": {k: (round(v, 1) if v is not None else None)
                        for k, v in signals.items()},
            "flags": flags}


def fmt(v):
    return "n/a" if v is None else f"{v:+.0f}"


def write_outputs(results, errors, cfg, demo):
    results.sort(key=lambda r: r["score"], reverse=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = ["# Stock scores", "",
             f"Updated: {stamp}" + (" (DEMO DATA, simulated prices)" if demo else ""),
             "",
             f"Scale -100 to +100. BUY at {cfg['buy_above']} or above, "
             f"SELL at {cfg['sell_below']} or below. Technical models only.",
             "", "| Symbol | Score | Rating | Trend | Momentum | Mean-rev | Risk | Flags | Last price date |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        s = r["signals"]
        lines.append(f"| {r['symbol']} | {r['score']:+.1f} | {r['label']} | "
                     f"{fmt(s['trend'])} | {fmt(s['momentum'])} | "
                     f"{fmt(s['mean_reversion'])} | {fmt(s['risk'])} | "
                     f"{', '.join(r['flags'])} | {r['last_date']} |")
    if errors:
        lines += ["", "## Could not score", ""]
        lines += [f"- {sym}: {msg}" for sym, msg in errors]
    lines += ["", "_Screening tool, not financial advice. Indicators describe "
              "past prices and do not predict the future._", ""]
    with open(os.path.join(HERE, "results.md"), "w") as f:
        f.write("\n".join(lines))
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump({"updated": stamp, "demo": demo, "results": results,
                   "errors": errors}, f, indent=2)


def main():
    demo = "--demo" in sys.argv
    key = os.environ.get("TWELVEDATA_API_KEY", "")
    if not demo and not key:
        sys.exit("Missing TWELVEDATA_API_KEY. Add it as a repository secret, "
                 "or run with --demo to test.")
    with open(os.path.join(HERE, "config.json")) as f:
        cfg = json.load(f)
    with open(os.path.join(HERE, "watchlist.csv"), newline="") as f:
        watch = [r for r in csv.DictReader(f)
                 if r["symbol"].strip() and not r["symbol"].startswith("#")]

    results, errors = [], []
    for i, row in enumerate(watch):
        sym, exch = row["symbol"].strip(), (row.get("exchange") or "").strip()
        name = f"{sym}:{exch}" if exch else sym
        try:
            if demo:
                dates, closes = demo_prices(name, cfg["bars"])
            else:
                if i > 0:
                    time.sleep(cfg["seconds_between_calls"])
                try:
                    dates, closes = fetch_prices(sym, exch, key, cfg["bars"])
                except RuntimeError as e:
                    if "credit" in str(e).lower() or "limit" in str(e).lower():
                        time.sleep(60)  # rate limit: wait a minute, retry once
                        dates, closes = fetch_prices(sym, exch, key, cfg["bars"])
                    else:
                        raise
            res = score_stock(closes, cfg)
            if res is None:
                errors.append((name, "not enough price history"))
                continue
            res.update(symbol=name, last_date=dates[-1])
            results.append(res)
        except Exception as e:  # keep going if one stock fails
            errors.append((name, str(e)[:120]))

    write_outputs(results, errors, cfg, demo)
    print(f"Scored {len(results)} stocks, {len(errors)} errors.")
    if not results:
        sys.exit(1)  # makes the GitHub Actions run show as failed


if __name__ == "__main__":
    main()
