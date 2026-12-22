import json
import pickle
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import StringIO
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st

try:
    import yfinance as yf  # only used for the index benchmark
except Exception:  # pragma: no cover
    yf = None

st.set_page_config(page_title="Signal Performance", page_icon="📈", layout="wide")

HORIZONS = [7, 10, 15, 30, 45]
BLUE, RED, GREEN, GRAY = "#2a78d6", "#e34948", "#1baf7a", "#888780"
PRICE_FILES = [
    "groww_price_cache_2year.pkl",
    "groww_price_cache_5year.pkl",
    "groww_price_cache_10year.pkl",
]

TEMPLATE_CSV = (
    "Date,Symbol,Marketcap,Sector\n"
    "01-09-2026,RELIANCE,Largecap,Energy\n"
    "03-09-2026,TATAMOTORS,Largecap,Auto\n"
    "08-09-2026,DIXON,Midcap,Consumer Durables\n"
)

# ------------------------------------------------------------------ look & feel
st.markdown(
    """
<style>
.block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1400px;}
#MainMenu, footer {visibility: hidden;}
h1 {font-weight: 700; letter-spacing: -0.02em; margin-bottom: 0.1rem;}
h2, h3 {letter-spacing: -0.01em;}
[data-testid="stMetric"] {
    background: rgba(128,128,128,0.08);
    border: 1px solid rgba(128,128,128,0.22);
    padding: 14px 16px; border-radius: 12px;
}
[data-testid="stMetricLabel"] {opacity: 0.75;}
[data-testid="stMetricValue"] {font-weight: 650;}
.stTabs [data-baseweb="tab-list"] {gap: 6px;}
.stTabs [data-baseweb="tab"] {padding: 8px 14px; border-radius: 8px 8px 0 0;}
div[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 12px;}
.strip {opacity: 0.7; font-size: 0.85rem; margin-bottom: 1rem;}
.strip b {opacity: 1;}
</style>
""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ price data (Groww cache)
def _store_sig():
    sig = []
    for f in PRICE_FILES:
        p = Path(f)
        sig.append((f, p.stat().st_mtime if p.exists() else 0))
    return tuple(sig)


@st.cache_resource(show_spinner=False, max_entries=2)
def _load_store(sig):
    store = {}
    for f, _ in sig:
        p = Path(f)
        if not p.exists():
            continue
        try:
            with open(p, "rb") as fh:
                c = pickle.load(fh)
            store.update(c.get("data", {}))
        except Exception:
            continue
    return store


def load_price_store():
    return _load_store(_store_sig())


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_groww(symbol):
    """Fallback for symbols that are not in the cache files."""
    try:
        from pygrowwapi.client import GrowwClient

        candles = GrowwClient().history_price(symbol, "5year", "1day")
        if not candles:
            return None
        idx = pd.to_datetime([c.timestamp for c in candles])
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_localize(None)
        d = pd.DataFrame(
            {
                "Open": [c.open for c in candles],
                "High": [c.high for c in candles],
                "Low": [c.low for c in candles],
                "Close": [c.close for c in candles],
                "Volume": [c.volume for c in candles],
            },
            index=idx.normalize(),
        )
        d = d[~d.index.duplicated(keep="last")].sort_index()
        return d.dropna(subset=["Close"])
    except Exception:
        return None


def get_ohlc(symbol, start):
    df = load_price_store().get(symbol)
    if df is None:
        df = fetch_groww(symbol)
    if df is None or df.empty:
        return None
    df = df[["Open", "High", "Low", "Close"]].dropna()
    df = df[df.index >= pd.Timestamp(start)]
    return df if not df.empty else None


def get_window(df, entry_idx, entry_date, n, mode):
    """Bars AFTER the entry day, up to horizon n. None if horizon not reached yet."""
    if mode == "Trading days":
        end = entry_idx + n
        if end >= len(df):
            return None
        return df.iloc[entry_idx + 1: end + 1]
    target = entry_date + pd.Timedelta(days=n)
    if df.index[-1] < target:
        return None
    w = df[(df.index > entry_date) & (df.index <= target)]
    return w if not w.empty else None


# ------------------------------------------------------------------ extra helpers
BREADTH_MIN = 200  # a broad price cache is needed for market breadth to mean anything


def get_hist(symbol):
    df = load_price_store().get(symbol)
    if df is None:
        df = fetch_groww(symbol)
    return df


def simulate_full(w, entry, sl, tg, use_sl, use_tg):
    # Walk the window day by day. Returns (end_return%, max_return%, exit_position),
    # where exit_position is the index inside w on which the trade ended.
    # SL is checked before Target on the same day (conservative).
    sl_p = entry * (1 - sl / 100)
    tg_p = entry * (1 + tg / 100)
    opens, highs, lows, closes = (
        w["Open"].values, w["High"].values, w["Low"].values, w["Close"].values,
    )
    run_max = None
    for i in range(len(w)):
        if use_sl and opens[i] <= sl_p:  # gap-down: exit at the open, not at SL
            gap = (opens[i] / entry - 1) * 100
            mx = (run_max / entry - 1) * 100 if run_max is not None else gap
            return gap, mx, i
        if use_sl and lows[i] <= sl_p:
            mx = (run_max / entry - 1) * 100 if run_max is not None else -sl
            return -sl, mx, i
        if use_tg and highs[i] >= tg_p:
            return tg, tg, i
        run_max = highs[i] if run_max is None else max(run_max, highs[i])
    return (closes[-1] / entry - 1) * 100, (run_max / entry - 1) * 100, len(w) - 1


def simulate(w, entry, sl, tg, use_sl, use_tg):
    r = simulate_full(w, entry, sl, tg, use_sl, use_tg)
    return r[0], r[1]


def rsi_wilder(close, n=14):
    # Wilder RSI seeded with a simple average (same as the scan on page 2)
    delta = close.diff()
    gain = delta.clip(lower=0).to_numpy()
    loss = (-delta.clip(upper=0)).to_numpy()
    size = len(close)
    ag = np.full(size, np.nan)
    al = np.full(size, np.nan)
    if size > n:
        ag[n] = gain[1:n + 1].mean()
        al[n] = loss[1:n + 1].mean()
        for i in range(n + 1, size):
            ag[i] = (ag[i - 1] * (n - 1) + gain[i]) / n
            al[i] = (al[i - 1] * (n - 1) + loss[i]) / n
    rs = np.divide(ag, al, out=np.full(size, np.nan), where=al != 0)
    out = 100.0 - 100.0 / (1.0 + rs)
    out[(al == 0) & (ag > 0)] = 100.0
    return pd.Series(out, index=close.index)


# (label, plain-language hint) for every feature measured on the signal day
FEATURES = {
    "f_rsi": ("RSI(14) on signal day", "Momentum strength right after the cross above 52."),
    "f_rsi_jump": ("RSI jump (today minus yesterday)", "How sharply RSI rose on the signal day."),
    "f_vol_ratio": ("Volume vs prior 20-day average (x)", "Above 1 means busier than usual."),
    "f_dist_200dma": ("Distance from 200-day average (%)", "Positive means trading above its long-term trend."),
    "f_dist_52w_high": ("Distance from 52-week high (%)", "0 means at the high; -30 means 30% below it."),
    "f_day_change": ("Signal-day price change (%)", "How much the stock moved on the signal day itself."),
    "f_mom_20d": ("20-day price change (%)", "The stock's recent run-up before the signal."),
    "f_turnover_cr": ("Avg daily turnover, 20 days (Rs crore)", "Liquidity: how much money changes hands daily."),
    "f_price": ("Share price (Rs)", "Cheap stocks versus expensive ones."),
    "f_breadth": ("Market breadth (% of stocks above 50-day avg)", "Is the whole market healthy or only this stock?"),
    "f_nifty_vs_50dma": ("Nifty vs its 50-day average (%)", "Index trend on the signal day (needs Yahoo)."),
}


def feature_frame(df):
    # Everything here uses data up to and including the signal day only.
    c, v = df["Close"], df["Volume"]
    out = pd.DataFrame(index=df.index)
    r = rsi_wilder(c, 14)
    out["f_rsi"] = r
    out["f_rsi_jump"] = r.diff()
    out["f_vol_ratio"] = v / v.rolling(20).mean().shift(1)
    out["f_dist_200dma"] = (c / c.rolling(200).mean() - 1) * 100
    out["f_dist_52w_high"] = (c / df["High"].rolling(250, min_periods=120).max() - 1) * 100
    out["f_day_change"] = c.pct_change() * 100
    out["f_mom_20d"] = (c / c.shift(20) - 1) * 100
    out["f_turnover_cr"] = (c * v).rolling(20).mean() / 1e7
    out["f_price"] = c
    return out.replace([np.inf, -np.inf], np.nan)


@st.cache_data(show_spinner=False, max_entries=2)
def breadth_series(sig):
    store = load_price_store()
    if len(store) < BREADTH_MIN:
        return None
    closes = pd.concat({k: d["Close"] for k, d in store.items()}, axis=1).sort_index()
    sma = closes.rolling(50, min_periods=50).mean()
    valid = sma.notna().sum(axis=1).replace(0, np.nan)
    return ((closes > sma).sum(axis=1) / valid * 100).dropna()


@st.cache_data(ttl=3600, show_spinner=False)
def nifty_close(start):
    if yf is None:
        return None
    try:
        df = yf.download("^NSEI", start=start, progress=False, auto_adjust=False)
    except Exception:
        return None
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    ser = df["Close"].dropna()
    ser.index = pd.to_datetime(ser.index).tz_localize(None)
    return ser


def _asof(series, dates):
    # last known value of `series` on or before each date (NaN where none)
    d = pd.to_datetime(pd.Series(dates).reset_index(drop=True))
    out = np.full(len(d), np.nan)
    ok = d.notna().values
    if ok.any():
        vals = series.sort_index().asof(pd.DatetimeIndex(d[ok]))
        out[ok] = np.asarray(vals, dtype=float)
    return out


def attach_market(df):
    df = df.copy()
    if "entry_date" not in df.columns:
        df["f_breadth"] = np.nan
        df["f_nifty_vs_50dma"] = np.nan
        return df
    ed = df["entry_date"]
    b = breadth_series(_store_sig())
    df["f_breadth"] = _asof(b, ed) if b is not None else np.nan
    df["f_nifty_vs_50dma"] = np.nan
    edt = pd.to_datetime(ed)
    if edt.notna().any():
        start = (edt.min() - pd.Timedelta(days=120)).strftime("%Y-%m-%d")
        nf = nifty_close(start)
        if nf is not None and len(nf) > 60:
            trend = ((nf / nf.rolling(50).mean() - 1) * 100).dropna()
            df["f_nifty_vs_50dma"] = _asof(trend, ed)
    return df


@st.cache_data(show_spinner=False, max_entries=4)
def split_events(sig, thr):
    store = load_price_store()
    rows = []
    for sym, d in store.items():
        c = d["Close"]
        if len(c) < 2:
            continue
        pc = c.pct_change() * 100
        hit = pc[pc.abs() > thr]
        for day, mv in hit.items():
            i = c.index.get_loc(day)
            prev, cur = float(c.iloc[i - 1]), float(c.iloc[i])
            if mv < 0:
                kind = "Price dropped (split / bonus?)"
            else:
                kind = "Price jumped (reverse split / demerger / bad data?)"
            rows.append(
                {"symbol": sym, "date": day, "prev_close": prev, "close": cur,
                 "move_pct": float(mv), "ratio": prev / cur if cur else np.nan, "kind": kind}
            )
    cols = ["symbol", "date", "prev_close", "close", "move_pct", "ratio", "kind"]
    return pd.DataFrame(rows, columns=cols)


def guard_flags(df, events):
    # A trade is flagged when a huge one-day move sits in the 90 days before entry
    # (RSI / PSAR may be distorted) or in the 70 days after entry (return is wrong).
    by_sym = {}
    if len(events):
        for sym, g in events.groupby("symbol"):
            by_sym[sym] = pd.DatetimeIndex(g["date"])
    if "entry_date" in df.columns:
        ed_all = pd.to_datetime(df["entry_date"])
    else:
        ed_all = pd.Series(pd.NaT, index=df.index)
    flags, evs = [], []
    for sym, ed in zip(df["symbol"], ed_all):
        arr = by_sym.get(sym)
        if arr is None or pd.isna(ed):
            flags.append("")
            evs.append(pd.NaT)
            continue
        before = arr[(arr >= ed - pd.Timedelta(days=90)) & (arr <= ed)]
        after = arr[(arr > ed) & (arr <= ed + pd.Timedelta(days=70))]
        if len(before) and len(after):
            flags.append("both")
        elif len(before):
            flags.append("before entry (indicators)")
        elif len(after):
            flags.append("after entry (returns)")
        else:
            flags.append("")
        hits = list(before) + list(after)
        evs.append(min(hits) if hits else pd.NaT)
    return pd.DataFrame({"flag": flags, "event": evs})


def inr(x):
    neg = x < 0
    s_ = str(int(round(abs(x))))
    if len(s_) > 3:
        head, tail = s_[:-3], s_[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s_ = ",".join(parts + [tail])
    return ("-" if neg else "") + "Rs " + s_


def make_paths(t):
    # For every trade: the day-by-day return from entry to exit (last value = realised return)
    paths = []
    for r in t.itertuples(index=False):
        h = get_hist(r.symbol)
        if h is None:
            continue
        seg = h["Close"].loc[pd.Timestamp(r.entry_date): pd.Timestamp(r.exit)]
        if len(seg) < 2:
            continue
        vals = (seg.values / r.entry_price - 1) * 100.0
        vals[-1] = r.ret
        paths.append(
            {"symbol": r.symbol, "entry": seg.index[0], "exit": seg.index[-1],
             "dates": seg.index, "vals": vals, "ret": float(r.ret)}
        )
    return paths


def run_portfolio(paths, capital, max_pos, cost, reinvest):
    # Fixed money per signal (capital / max_pos), never more than max_pos open at once,
    # one position per stock, round-trip cost charged when the trade is closed.
    if not paths:
        return None
    paths = sorted(paths, key=lambda p: (p["entry"], p["symbol"]))
    D = pd.DatetimeIndex(np.unique(np.concatenate([p["dates"].values for p in paths])))
    n = len(D)
    pnl = np.zeros(n)
    invested = np.zeros(n)
    count = np.zeros(n)
    open_pos, pending = {}, []
    realized = 0.0
    skipped_full = skipped_dup = 0
    taken = []
    for p in paths:
        for sym in [k for k, ex in open_pos.items() if ex <= p["entry"]]:
            del open_pos[sym]
        if reinvest:
            still = []
            for ex, pl in pending:
                if ex <= p["entry"]:
                    realized += pl
                else:
                    still.append((ex, pl))
            pending = still
        if p["symbol"] in open_pos:
            skipped_dup += 1
            continue
        if len(open_pos) >= max_pos:
            skipped_full += 1
            continue
        size = ((capital + realized) if reinvest else capital) / max_pos
        net = p["ret"] - cost
        idx = D.get_indexer(p["dates"])
        vals = p["vals"].copy()
        vals[-1] = net
        i0, i1 = int(idx[0]), int(idx[-1])
        full = pd.Series(vals, index=idx).reindex(np.arange(i0, i1 + 1)).ffill().values
        pnl[i0:i1 + 1] += size * full / 100.0
        pnl[i1 + 1:] += size * net / 100.0
        # capital is tied up overnight: entry day up to (not including) the exit day
        invested[i0:i1] += size
        count[i0:i1] += 1
        open_pos[p["symbol"]] = p["exit"]
        pending.append((p["exit"], size * net / 100.0))
        taken.append(
            {"symbol": p["symbol"], "entry": p["entry"], "exit": p["exit"],
             "size": size, "return_net": net, "pnl": size * net / 100.0}
        )
    if not taken:
        return None
    eq = pd.Series(capital + pnl, index=D)
    dd = (eq / eq.cummax() - 1) * 100
    trough = dd.idxmin()
    peak_date = eq.loc[:trough].idxmax()
    span = (D[-1] - D[0]).days
    total = (eq.iloc[-1] / capital - 1) * 100
    tk = pd.DataFrame(taken)
    gains = tk.loc[tk["pnl"] > 0, "pnl"].sum()
    losses = -tk.loc[tk["pnl"] < 0, "pnl"].sum()
    return {
        "eq": eq, "dd": dd,
        "invested": pd.Series(invested, index=D), "count": pd.Series(count, index=D),
        "taken": tk, "skipped_full": skipped_full, "skipped_dup": skipped_dup,
        "total_pct": total, "max_dd_pct": float(dd.min()),
        "dd_peak": peak_date, "dd_trough": trough, "span": span,
        "cagr_pct": ((1 + total / 100) ** (365 / span) - 1) * 100 if span >= 180 and total > -100 else np.nan,
        "win": (tk["return_net"] > 0).mean() * 100,
        "pf": gains / losses if losses > 0 else np.inf,
        "avg_use_pct": invested.mean() / capital * 100,
        "max_open": int(count.max()),
    }


def plot_equity(r, capital, drawdown=True):
    cd = pd.DataFrame(
        {"date": r["eq"].index, "equity": r["eq"].values,
         "drawdown": r["dd"].values, "open": r["count"].values}
    )
    base = alt.Chart(cd).encode(x=alt.X("date:T", title=None))
    line = base.mark_line(color=BLUE, strokeWidth=2).encode(
        y=alt.Y("equity:Q", scale=alt.Scale(zero=False), title="Portfolio value (Rs)"),
        tooltip=[alt.Tooltip("date:T", format="%d-%b-%Y"),
                 alt.Tooltip("equity:Q", format=",.0f"),
                 alt.Tooltip("open:Q", title="Open positions")],
    )
    start = (
        alt.Chart(pd.DataFrame({"y": [capital]}))
        .mark_rule(color=GRAY, strokeDash=[4, 4]).encode(y="y:Q")
    )
    show(start + line)
    if drawdown:
        st.caption("Drop from the highest value so far. This is the pain you would actually feel:")
        show(
            base.mark_area(color=RED, opacity=0.35, line={"color": RED}).encode(
                y=alt.Y("drawdown:Q", title="Drawdown %"),
                tooltip=[alt.Tooltip("date:T", format="%d-%b-%Y"),
                         alt.Tooltip("drawdown:Q", format=".1f")],
            ).properties(height=160)
        )


def feature_table(t):
    rows = []
    for col, (label, hint) in FEATURES.items():
        if col not in t.columns:
            continue
        d = t[[col, "ret"]].dropna()
        if len(d) < 30:
            continue
        x = d[col].reset_index(drop=True)
        y = d["ret"].reset_index(drop=True)
        rho = x.corr(y, method="spearman")
        if pd.isna(rho):
            continue
        k = len(d)
        tstat = rho * np.sqrt((k - 2) / max(1e-9, 1 - rho ** 2))
        half = k // 2
        r1 = x[:half].corr(y[:half], method="spearman")
        r2 = x[half:].corr(y[half:], method="spearman")
        same = (not pd.isna(r1)) and (not pd.isna(r2)) and (np.sign(r1) == np.sign(r2) == np.sign(rho))
        win = y > 0
        mw = x[win].median() if win.any() else np.nan
        ml = x[~win].median() if (~win).any() else np.nan
        if abs(tstat) >= 3 and same:
            verdict = "✅ Promising"
        elif abs(tstat) >= 2 and same:
            verdict = "🟡 Weak signal"
        elif abs(tstat) >= 2:
            verdict = "⚠️ Unstable"
        else:
            verdict = "⬜ Noise"
        rows.append(
            {"key": col, "Feature": label, "Winners median": mw, "Losers median": ml,
             "Correlation": rho, "Reliability": abs(tstat), "Both halves agree": "yes" if same else "no",
             "Verdict": verdict, "Trades": k}
        )
    cols = ["key", "Feature", "Winners median", "Losers median", "Correlation",
            "Reliability", "Both halves agree", "Verdict", "Trades"]
    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values("Reliability", ascending=False).reset_index(drop=True)


def bucket_stats(t, col, q=5):
    d = t[[col, "ret"]].dropna()
    if len(d) < 20:
        return None
    try:
        d = d.assign(bucket=pd.qcut(d[col], q, duplicates="drop"))
    except ValueError:
        return None
    g = d.groupby("bucket", observed=True).agg(
        trades=("ret", "size"), avg=("ret", "mean"),
        win=("ret", lambda z: (z > 0).mean() * 100),
    ).reset_index()
    g["label"] = [("%.1f to %.1f" % (iv.left, iv.right)) for iv in g["bucket"]]
    return g[["label", "trades", "avg", "win"]]


SCENARIOS = {"sl": (True, False), "tg": (False, True), "sltg": (True, True)}


def build(raw, mode, sl, tg):
    rows = []
    bar = st.progress(0.0, text="Reading prices...")
    feat_cache = {}
    for k, r in enumerate(raw.itertuples(index=False)):
        out = {
            "date": r.date.date(), "symbol": r.symbol,
            "marketcap": r.marketcap, "sector": r.sector,
            "ticker": f"NSE:{r.symbol}",
        }
        df = get_ohlc(r.symbol, (r.date - pd.Timedelta(days=5)).strftime("%Y-%m-%d"))
        if df is not None:
            after = df[df.index >= r.date]
            if not after.empty:
                entry_date = after.index[0]
                entry_idx = df.index.get_loc(entry_date)
                entry = float(df["Close"].iloc[entry_idx])
                out["CMP"] = float(df["Close"].iloc[-1])
                out["cmp_date"] = df.index[-1]
                out["entry_price"] = entry
                out["entry_date"] = entry_date
                hist_full = get_hist(r.symbol)
                if hist_full is not None and entry_date in hist_full.index:
                    if r.symbol not in feat_cache:
                        feat_cache[r.symbol] = feature_frame(hist_full)
                    frow = feat_cache[r.symbol].loc[entry_date]
                    for fcol, fval in frow.items():
                        out[fcol] = float(fval) if pd.notna(fval) else np.nan
                for n in HORIZONS:
                    w = get_window(df, entry_idx, entry_date, n, mode)
                    if w is None:
                        continue
                    end_ret, max_ret = simulate(w, entry, sl, tg, False, False)
                    out[f"price_{n}"] = float(w["Close"].iloc[-1])
                    out[f"ret_{n}%"] = end_ret
                    out[f"max_{n}%"] = max_ret
                    out[f"mae_{n}%"] = (w["Low"].min() / entry - 1) * 100
                    out[f"end_{n}"] = w.index[-1]
                    for sc, (u_sl, u_tg) in SCENARIOS.items():
                        e, m, ix = simulate_full(w, entry, sl, tg, u_sl, u_tg)
                        out[f"x_end_{sc}_{n}%"] = e
                        out[f"x_max_{sc}_{n}%"] = m
                        out[f"x_exit_{sc}_{n}"] = w.index[ix]
        rows.append(out)
        if k % 25 == 0 or k == len(raw) - 1:
            bar.progress((k + 1) / len(raw), text=f"Analysing {k + 1}/{len(raw)}")
    bar.empty()
    return pd.DataFrame(rows)


def color(v):
    if pd.isna(v):
        return ""
    if v > 0:
        return "background-color:rgba(27,175,122,0.28)"
    if v < 0:
        return "background-color:rgba(227,73,72,0.28)"
    return ""


# ------------------------------------------------------------------ signal sources
def raw_from_scan():
    s = st.session_state.get("scan_signals")
    if s is None or len(s) == 0:
        return None
    raw = pd.DataFrame(
        {
            "date": pd.to_datetime(s["Date"]),
            "symbol": s["Symbol"].astype(str).str.upper(),
            "marketcap": "Unknown",
            "sector": "Unknown",
        }
    )
    return raw.sort_values("date").reset_index(drop=True)


def load_csv(up):
    raw = pd.read_csv(up, encoding="utf-8-sig")
    cols = {re.sub(r"[^a-z]", "", str(c).lower()): c for c in raw.columns}

    def pick(*names):
        for n in names:
            for k, orig in cols.items():
                if k == n or k.startswith(n):
                    return orig
        return None

    dcol = pick("date")
    scol = pick("symbol", "nsecode", "ticker", "stock", "name")
    if dcol is None or scol is None:
        st.error(f"Need a Date and a Symbol column. Columns found: {list(raw.columns)}")
        st.stop()
    mcol = pick("marketcap", "mcap", "cap")
    xcol = pick("sector", "industry")

    d = pd.to_datetime(raw[dcol], format="%Y-%m-%d", errors="coerce")
    bad = d.isna()
    if bad.any():
        d[bad] = pd.to_datetime(raw.loc[bad, dcol], dayfirst=True, errors="coerce")

    sym = (
        raw[scol].astype(str).str.strip().str.upper()
        .str.replace("NSE:", "", regex=False).str.replace(".NS", "", regex=False)
    )
    out = pd.DataFrame(
        {
            "date": d,
            "symbol": sym,
            "marketcap": raw[mcol].astype(str).str.strip().str.title() if mcol else "Unknown",
            "sector": raw[xcol].astype(str).str.strip() if xcol else "Unknown",
        }
    )
    return out.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)


# ------------------------------------------------------------------ sector and marketcap
# NSE publishes the members of its Nifty indices as small CSV files. Every file lists an
# Industry for each stock, and the index a stock belongs to gives its size bucket.
IDX_FILES = {  # file name -> size bucket (order matters: the biggest bucket wins)
    "ind_nifty100list.csv": "Largecap",
    "ind_niftymidcap150list.csv": "Midcap",
    "ind_niftysmallcap250list.csv": "Smallcap",
    "ind_niftymicrocap250_list.csv": "Microcap",
    "ind_nifty500list.csv": None,  # industry only
}
BUCKETS = ["Largecap", "Midcap", "Smallcap", "Microcap"]
IDX_BASES = [
    "https://www.niftyindices.com/IndexConstituent/",
    "https://niftyindices.com/IndexConstituent/",
    "https://archives.nseindia.com/content/indices/",
]
IDX_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Accept": "text/csv,*/*"}
NOT_IN_INDEX = "Not in Nifty indices"
NOT_IN_AMFI = "Not in AMFI list"
AMFI_CSV = Path("amfi_marketcap.csv")
AMFI_GLOB = "AverageMarketCapitalization*.xlsx"
_MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
CLASS_CACHE = Path("classification_cache.csv")
CLASS_OVERRIDES = Path("classification_overrides.csv")
YAHOO_CACHE = Path("sector_yahoo_cache.json")  # older file, still read
ONLINE_CACHE = Path("online_classification_cache.json")
TORUS_URL = "https://connects.torusdigital.com/api/v1/stocks"
UNKNOWN_VALUES = {"", "unknown", "nan", "none", "-", "na", "n/a"}
NSE_HOME = "https://www.nseindia.com"
NSE_API = "https://www.nseindia.com/api/quote-equity"
NSE_DELAY = 0.35  # seconds between requests, NSE blocks fast scrapers
GROWW_API = "https://groww.in/v1/api"
GROWW_DELAY = 0.2  # seconds between Groww requests
GROWW_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
}
NSE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/get-quotes/equity",
}
NSE_LEVELS = {"sector": "Sector (22 groups, same names as the Nifty lists)", "macro": "Macro-economic sector (12)",
              "industry": "Industry (59)", "basic": "Basic industry (about 200)"}


def _is_unknown(v):
    if v is None:
        return True
    if isinstance(v, float) and np.isnan(v):
        return True
    return str(v).strip().lower() in UNKNOWN_VALUES


def _read_index_csv(name, remote_ok):
    # local copy first (drop the file next to the app), then NSE's servers
    text = None
    tried_remote = False
    local = Path(name)
    if local.exists():
        try:
            text = local.read_text(encoding="utf-8-sig", errors="ignore")
        except Exception:
            text = None
    if text is None and remote_ok:
        tried_remote = True
        for base in IDX_BASES:
            try:
                r = requests.get(base + name, headers=IDX_UA, timeout=8)
                if r.ok and "symbol" in r.text[:600].lower():
                    text = r.text
                    break
            except Exception:
                continue
    if text is None:
        return None, tried_remote
    try:
        df = pd.read_csv(StringIO(text))
    except Exception:
        return None, tried_remote
    df.columns = [str(c).strip().upper() for c in df.columns]
    if "SYMBOL" not in df.columns:
        return None, tried_remote
    if "INDUSTRY" in df.columns:
        ind = df["INDUSTRY"].astype(str).str.strip()
    else:
        ind = pd.Series("", index=df.index)
    out = pd.DataFrame({"symbol": df["SYMBOL"].astype(str).str.strip().str.upper(), "industry": ind})
    return out, tried_remote


def _download_classification():
    industry, bucket = {}, {}
    remote_ok = True
    for name, b in IDX_FILES.items():
        df, tried = _read_index_csv(name, remote_ok)
        if df is None:
            if tried:
                remote_ok = False  # offline or blocked: do not wait for every other file
            continue
        for sym, ind in zip(df["symbol"], df["industry"]):
            if not _is_unknown(ind):
                industry.setdefault(sym, ind)
            if b and sym not in bucket:
                bucket[sym] = b
    syms = sorted(set(industry) | set(bucket))
    return pd.DataFrame(
        {
            "symbol": syms,
            "sector": [industry.get(x, "Unknown") for x in syms],
            "marketcap": [bucket.get(x, "Unknown") for x in syms],
        }
    )


def classification_tables():
    # (table, complete, message). Kept per session and saved to classification_cache.csv.
    if "class_pack" in st.session_state:
        return st.session_state["class_pack"]
    cols = ["symbol", "sector", "marketcap"]
    fresh = CLASS_CACHE.exists() and (time.time() - CLASS_CACHE.stat().st_mtime) < 7 * 86400
    if fresh:
        tbl = pd.read_csv(CLASS_CACHE, keep_default_na=False)
        msg = "Using the saved Nifty classification (classification_cache.csv)."
    else:
        d = _download_classification()
        if len(d) >= 100:
            d.to_csv(CLASS_CACHE, index=False)
            tbl = d
            msg = f"Loaded the Nifty index lists ({len(d)} stocks) and saved them."
        elif CLASS_CACHE.exists():
            tbl = pd.read_csv(CLASS_CACHE, keep_default_na=False)
            msg = "Could not download new lists, using the older saved copy."
        else:
            tbl = pd.DataFrame(columns=cols)
            msg = (
                "Could not get the Nifty index lists. Download the five CSV files named in the "
                "help text into the app folder, or upload your own mapping below."
            )
    complete = set(BUCKETS) <= set(tbl["marketcap"])
    pack = (tbl, complete, msg)
    st.session_state["class_pack"] = pack
    return pack


def _amfi_period_end(title, filename):
    m = re.search(r"ended\s+(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})", str(title))
    if m:
        mon = _MONTHS.get(m.group(2)[:3].lower())
        if mon:
            return pd.Timestamp(int(m.group(3)), mon, int(m.group(1)))
    m = re.search(r"(\d{1,2})([A-Za-z]{3})(\d{4})", str(filename))
    if m:
        mon = _MONTHS.get(m.group(2).lower())
        if mon:
            return pd.Timestamp(int(m.group(3)), mon, int(m.group(1)))
    return None


def parse_amfi_excel(src, filename):
    # AMFI's half-yearly "Average Market Capitalization" sheet -> one row per NSE symbol
    head = pd.read_excel(src, header=None, nrows=1)
    title = str(head.iloc[0, 0])
    if hasattr(src, "seek"):
        src.seek(0)
    df = pd.read_excel(src, header=1)

    def find(*keys):
        for c in df.columns:
            low = str(c).lower()
            if all(k in low for k in keys):
                return c
        return None

    nse, cat, isin, name = find("nse", "symbol"), find("categorization"), find("isin"), find("company")
    if nse is None or cat is None:
        raise ValueError("This is not an AMFI market-cap sheet (needs 'NSE Symbol' and 'Categorization' columns).")
    period = _amfi_period_end(title, filename)
    if period is None:
        raise ValueError("Could not read the period end date from the title row or the file name.")
    mc_cols = [c for c in df.columns if "6 month" in str(c).lower() and "avg" in str(c).lower()]
    sym = df[nse].astype(str).str.strip().str.upper()
    ok = ~sym.isin(["-", "NAN", "", "NONE"])
    avg = pd.concat([pd.to_numeric(df[c], errors="coerce") for c in mc_cols], axis=1).mean(axis=1) if mc_cols else np.nan
    out = pd.DataFrame(
        {
            "symbol": sym[ok],
            "marketcap": df.loc[ok, cat].map(_norm_cap),
            "isin": df.loc[ok, isin].astype(str).str.strip().str.upper() if isin else "",
            "company": df.loc[ok, name].astype(str).str.strip() if name else "",
            "avg_mcap_cr": (avg[ok].round(1) if mc_cols else np.nan),
        }
    )
    out = out[out["marketcap"] != ""].drop_duplicates("symbol")
    out["period_end"] = period.strftime("%Y-%m-%d")
    return out.reset_index(drop=True)


def save_amfi(new_df):
    # merge one half-yearly list into amfi_marketcap.csv (same period replaces the old rows)
    cols = ["symbol", "marketcap", "isin", "company", "avg_mcap_cr", "period_end"]
    if AMFI_CSV.exists():
        old = pd.read_csv(AMFI_CSV, keep_default_na=False, dtype=str)
        old = old[~old["period_end"].isin(set(new_df["period_end"]))]
        new_df = pd.concat([old[cols], new_df[cols].astype(str)], ignore_index=True)
    new_df[cols].to_csv(AMFI_CSV, index=False)


def sync_amfi_folder():
    # any AverageMarketCapitalization*.xlsx lying next to the app is imported once
    have = set()
    if AMFI_CSV.exists():
        try:
            have = set(pd.read_csv(AMFI_CSV, keep_default_na=False, dtype=str)["period_end"])
        except Exception:
            have = set()
    for f in sorted(Path(".").glob(AMFI_GLOB)):
        try:
            df = parse_amfi_excel(str(f), f.name)
        except Exception:
            continue
        if len(df) and df["period_end"].iloc[0] not in have:
            save_amfi(df)
            have.add(df["period_end"].iloc[0])


def amfi_tables():
    # (symbol -> [(period_end, category), ...] oldest first, ISIN -> symbol, period list)
    if "amfi_pack" in st.session_state:
        return st.session_state["amfi_pack"]
    sync_amfi_folder()
    by_sym, isin_map, periods, cuts, sym_isin = {}, {}, [], {}, {}
    if AMFI_CSV.exists():
        try:
            d = pd.read_csv(AMFI_CSV, keep_default_na=False, dtype=str)
            d["pe"] = pd.to_datetime(d["period_end"])
            d = d.sort_values("pe")
            for sym, cap, pe, isin in zip(d["symbol"], d["marketcap"], d["pe"], d["isin"]):
                by_sym.setdefault(sym, []).append((pe, cap))
                if isin:
                    isin_map[isin] = sym
                    sym_isin[sym] = isin
            periods = sorted(d["pe"].unique())
            d["mc"] = pd.to_numeric(d["avg_mcap_cr"], errors="coerce")
            for pe, g in d.groupby("pe"):
                big = g.loc[g["marketcap"] == "Largecap", "mc"].min()
                mid = g.loc[g["marketcap"] == "Midcap", "mc"].min()
                if pd.notna(big) and pd.notna(mid):
                    cuts[pe] = (float(big), float(mid))
        except Exception:
            by_sym, isin_map, periods, cuts, sym_isin = {}, {}, [], {}, {}
    st.session_state["amfi_cuts"] = cuts
    st.session_state["amfi_sym_isin"] = sym_isin
    pack = (by_sym, isin_map, periods)
    st.session_state["amfi_pack"] = pack
    return pack


def cap_from_mcap(value, when, cuts):
    # value in Rs crore. Uses the cutoffs of the list that applied on that date.
    if not cuts:
        return None
    items = sorted(cuts.items())
    chosen = items[-1][1]
    if not pd.isna(when):
        chosen = items[0][1]
        for pe, c in items:
            if pe < when:
                chosen = c
            else:
                break
    big, mid = chosen
    if value >= big:
        return "Largecap"
    if value >= mid:
        return "Midcap"
    return "Smallcap"


def amfi_cap(by_sym, sym, when):
    # the list that was already published on the signal date; older than every list -> oldest list
    lst = by_sym.get(sym)
    if not lst:
        return None
    if pd.isna(when):
        return lst[-1][1]
    best = None
    for pe, cap in lst:
        if pe < when:
            best = cap
        else:
            break
    return best if best is not None else lst[0][1]


def load_overrides():
    # your own corrections: classification_overrides.csv and/or the uploaded mapping
    frames = []
    if CLASS_OVERRIDES.exists():
        try:
            frames.append(pd.read_csv(CLASS_OVERRIDES, keep_default_na=False))
        except Exception:
            pass
    up = st.session_state.get("map_up")
    if up is not None:
        try:
            up.seek(0)
            frames.append(pd.read_csv(up, keep_default_na=False))
        except Exception:
            pass
    out = {}
    for f in frames:
        cols = {re.sub(r"[^a-z]", "", str(c).lower()): c for c in f.columns}
        sc = cols.get("symbol") or cols.get("ticker")
        ic = cols.get("isin")
        if sc is None and ic is None:
            continue
        isin_map = amfi_tables()[1] if sc is None else {}
        secc = cols.get("sector") or cols.get("industry")
        capc = next((cols[k] for k in cols if ("market" in k or k in ("cap", "mcap")) and "cr" in k), None)
        if capc is None:
            capc = next((cols[k] for k in cols if k.startswith("market") or k in ("cap", "mcap")), None)
        for _, r in f.iterrows():
            if sc is not None:
                sym = str(r[sc]).strip().upper().replace(".NS", "")
            else:
                sym = isin_map.get(str(r[ic]).strip().upper(), "")
            if not sym:
                continue
            sec = str(r[secc]).strip() if secc else ""
            cap = str(r[capc]).strip() if capc else ""
            try:
                cap = "#mcap:" + str(float(cap.replace(",", "")))  # a number means Rs crore
            except ValueError:
                pass
            out[sym] = (sec, cap)
    return out


def _migrate_entry(v):
    # entry layout: NSE levels macro / sector / industry / basic, alt_sector (Torus or Yahoo),
    # cap (Torus), and flags n / t / y = NSE / Torus / Yahoo has answered
    if isinstance(v, str):
        return {"alt_sector": v, "alt_src": "yahoo" if v else "", "y": 1}
    if not isinstance(v, dict):
        return {}
    if "alt_sector" in v or "n" in v or "g" in v:
        return v
    src = v.get("src", "")
    out = {
        "alt_sector": v.get("sector", ""),
        "alt_src": src if src in ("torus", "yahoo") else "",
        "cap": v.get("cap", ""),
        "t": v.get("t", 0),
    }
    if src in ("yahoo", "none"):
        out["y"] = 1
    return out


def load_online_cache():
    out = {}
    for path in (YAHOO_CACHE, ONLINE_CACHE):  # older file first, newer entries win
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        for k, v in data.items():
            out[k] = _migrate_entry(v)
    return out


def _save_online_cache(cache):
    ONLINE_CACHE.write_text(json.dumps(cache), encoding="utf-8")


def _norm_cap(label):
    t = re.sub(r"[^a-z]", "", str(label).lower())
    return {"largecap": "Largecap", "midcap": "Midcap", "smallcap": "Smallcap", "microcap": "Microcap"}.get(t, "")


def _torus_one(sym):
    # (symbol, status, sector, cap, error). status: ok / notfound / error.
    # Only an exact NSE-symbol match counts, never the first fuzzy search hit.
    try:
        r = requests.get(
            TORUS_URL, params={"query": sym, "page": 1, "limit": 10},
            headers={"accept": "application/json"}, timeout=10,
        )
        if r.status_code != 200:
            return sym, "error", "", "", f"HTTP {r.status_code}"
        data = r.json()
    except Exception as e:
        return sym, "error", "", "", f"{type(e).__name__}: {e}"
    if isinstance(data, dict):
        data = data.get("data") or data.get("results") or []
    if not isinstance(data, list):
        data = []
    for it in data:
        if isinstance(it, dict) and str(it.get("nsesymbol", "")).strip().upper() == sym:
            sector = str(it.get("sectorname") or it.get("industryname") or "").strip()
            return sym, "ok", sector, _norm_cap(it.get("mcaptype", "")), ""
    return sym, "notfound", "", "", ""


def _yahoo_one(sym):
    # (sector, ok). ok is False when the request itself failed, so it is not remembered.
    try:
        info = yf.Ticker(sym + ".NS").info
    except Exception:
        return "", False
    return str((info or {}).get("sector") or ""), True


def _nse_session():
    try:
        sess = requests.Session()
        sess.headers.update(NSE_HEADERS)
        sess.get(NSE_HOME, timeout=10)  # NSE only answers after the home page has set its cookies
        return sess
    except Exception:
        return None


def _nse_one(sess, sym):
    # (status, levels, error). status: ok / notfound / error
    try:
        r = sess.get(NSE_API, params={"symbol": sym}, timeout=10)
    except Exception as e:
        return "error", {}, f"{type(e).__name__}: {e}"
    if r.status_code == 404:
        return "notfound", {}, ""
    if r.status_code != 200:
        return "error", {}, f"HTTP {r.status_code}"
    try:
        data = r.json()
    except Exception:
        return "error", {}, "the answer was not JSON (probably blocked)"
    info = data.get("industryInfo") if isinstance(data, dict) else None
    if not isinstance(info, dict) or not any(info.values()):
        return "notfound", {}, ""

    def clean(k):
        v = str(info.get(k) or "").strip()
        return "" if _is_unknown(v) else v

    levels = {"macro": clean("macro"), "sector": clean("sector"),
              "industry": clean("industry"), "basic": clean("basicIndustry")}
    return "ok", levels, ""


def _dicts_with_key(obj, key_names):
    if isinstance(obj, dict):
        if any(k in obj for k in key_names):
            yield obj
        for v in obj.values():
            yield from _dicts_with_key(v, key_names)
    elif isinstance(obj, list):
        for v in obj:
            yield from _dicts_with_key(v, key_names)


def _groww_get(sess, path, params=None):
    try:
        r = sess.get(GROWW_API + path, params=params, timeout=15)
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"
    if r.status_code != 200:
        return None, f"HTTP {r.status_code}"
    try:
        return r.json(), ""
    except Exception:
        return None, "the answer was not JSON"


def _groww_pick(search, sym, isin):
    # Which search hit is our company? ISIN first, then the symbol, then a single hit. Never a guess.
    cands = list(_dicts_with_key(search, ("search_id", "searchId")))

    def sid(c):
        return c.get("search_id") or c.get("searchId")

    def vals(c):
        return [str(v).strip().upper() for v in c.values() if isinstance(v, (str, int))]

    if isin:
        for c in cands:
            if isin.upper() in vals(c):
                return sid(c)
    for c in cands:
        if sym.upper() in vals(c):
            return sid(c)
    if len(cands) == 1:
        return sid(cands[0])
    return None


def _groww_one(sess, sym, isin, known_id=""):
    # (status, fields, error). status: ok / notfound / error
    sid = known_id
    if not sid:
        data, err = _groww_get(
            sess, "/search/v1/entity",
            {"app": "false", "entity_type": "stocks", "page": 0, "q": sym, "size": 6},
        )
        if data is None:
            return "error", {}, err
        sid = _groww_pick(data, sym, isin)
        if not sid:
            return "notfound", {}, ""
    det, err = _groww_get(sess, f"/stocks_data/v1/company/search_id/{sid}")
    if det is None:
        return ("notfound", {}, "") if err == "HTTP 404" else ("error", {}, err)
    header = det.get("header") if isinstance(det, dict) else None
    if not isinstance(header, dict):
        return "notfound", {}, ""
    h_isin = str(header.get("isin") or "").strip().upper()
    if isin and h_isin and h_isin != isin.upper():
        return "notfound", {}, ""  # a different company with a similar name
    name = str(header.get("industryName") or "").strip()
    if _is_unknown(name):
        return "notfound", {}, ""
    return "ok", {"g_sector": name, "g_code": str(header.get("industryCodeV2") or ""), "g_id": sid}, ""


def groww_fill(symbols, cache):
    # Groww's industry for each stock: two polite requests per stock, saved as it goes.
    amfi_tables()
    sym_isin = st.session_state.get("amfi_sym_isin", {})
    sess = requests.Session()
    sess.headers.update(GROWW_HEADERS)
    bar = st.progress(0.0, text=f"Groww sector 0/{len(symbols)}")
    found = notfound = 0
    errors_in_row = 0
    aborted = None
    for i, sym in enumerate(symbols, 1):
        old = cache.get(sym, {})
        status, fields_, err = _groww_one(sess, sym, sym_isin.get(sym, ""), old.get("g_id", ""))
        if status == "error":
            errors_in_row += 1
            if errors_in_row >= 5:
                aborted = err
                break
        else:
            errors_in_row = 0
            entry = dict(old)
            entry["g"] = 1
            if status == "ok":
                entry.update(fields_)
                found += 1
            else:
                notfound += 1
            cache[sym] = entry
        if i % 10 == 0 or i == len(symbols):
            bar.progress(i / len(symbols), text=f"Groww sector {i}/{len(symbols)}")
        if i % 25 == 0:
            _save_online_cache(cache)
        time.sleep(GROWW_DELAY)
    bar.empty()
    _save_online_cache(cache)
    msgs = [f"Groww: {found} stocks classified, {notfound} not found."]
    if aborted:
        msgs.append(
            f"Groww stopped answering ({aborted}). Stopped after 5 failures in a row. Progress is saved; try again later."
        )
    return msgs


def nse_fill(symbols, cache):
    # NSE's own classification, one polite request per stock. Saved as it goes, so it can resume.
    sess = _nse_session()
    if sess is None:
        return ["Could not open a session with nseindia.com (offline or blocked)."]
    bar = st.progress(0.0, text=f"NSE classification 0/{len(symbols)}")
    found = notfound = 0
    errors_in_row = 0
    aborted = None
    for i, sym in enumerate(symbols, 1):
        status, levels, err = _nse_one(sess, sym)
        if status == "error":
            errors_in_row += 1
            if errors_in_row == 2:
                sess = _nse_session() or sess  # the cookies may have expired
            if errors_in_row >= 5:
                aborted = err
                break
        else:
            errors_in_row = 0
            entry = dict(cache.get(sym, {}))
            entry["n"] = 1
            if status == "ok":
                entry.update(levels)
                found += 1
            else:
                notfound += 1
            cache[sym] = entry
        if i % 10 == 0 or i == len(symbols):
            bar.progress(i / len(symbols), text=f"NSE classification {i}/{len(symbols)}")
        if i % 25 == 0:
            _save_online_cache(cache)
        time.sleep(NSE_DELAY)
    bar.empty()
    _save_online_cache(cache)
    msgs = [f"NSE classification: {found} stocks classified, {notfound} not found."]
    if aborted:
        msgs.append(
            f"NSE stopped answering ({aborted}). Stopped after 5 failures in a row. Progress is saved; "
            "try again later or from your own PC."
        )
    return msgs


def _lookup_one(sym, torus_ok, want_sector=True):
    # fallback providers for one stock; returns a partial entry to merge, or None if all failed
    out = {}
    if torus_ok:
        _, status, sector, cap, _err = _torus_one(sym)
        if status == "ok":
            out.update({"cap": cap, "t": 1})
            if sector:
                out.update({"alt_sector": sector, "alt_src": "torus"})
        elif status == "notfound":
            out["t"] = 1
    if want_sector and not out.get("alt_sector") and yf is not None:
        ysec, ok = _yahoo_one(sym)
        if ok:
            out["y"] = 1
            if ysec:
                out.update({"alt_sector": ysec, "alt_src": "yahoo"})
    return out or None


def _needs_lookup(entry):
    # False once the chosen source gave a sector, or every available provider has been asked
    if st.session_state.get("sector_source", "groww") == "groww":
        if entry.get("g") != 1:
            return True
        if entry.get("g_sector"):
            return False
        if yf is not None:
            return entry.get("y") != 1
        return entry.get("t") != 1
    if entry.get("n") != 1:
        return True
    if entry.get("sector"):
        return False
    return entry.get("t") != 1 or (yf is not None and entry.get("y") != 1)


def lookup_online(symbols, workers=4, fallback_for=None):
    # 1) Groww (default) or NSE, 2) Torus / Yahoo for stocks the first source could not classify.
    # Real answers (including "not found") are saved; failed requests are retried next time.
    cache = load_online_cache()
    msgs = []
    if st.session_state.get("sector_source", "groww") == "groww":
        todo_g = [x for x in symbols if cache.get(x, {}).get("g") != 1]
        if todo_g:
            msgs.extend(groww_fill(todo_g, cache))
            cache = load_online_cache()
    else:
        todo_n = [x for x in symbols if cache.get(x, {}).get("n") != 1]
        if todo_n:
            msgs.extend(nse_fill(todo_n, cache))
            cache = load_online_cache()

    need_cap = not bool(amfi_tables()[0])  # without the AMFI list, Torus is the only cap source left

    def entry(x):
        return cache.get(x, {})

    def want_sector(x):
        return not entry(x).get("sector") and not entry(x).get("alt_sector") and not entry(x).get("g_sector")

    rest = [x for x in symbols if want_sector(x) or (need_cap and entry(x).get("t") != 1)]
    if st.session_state.get("sector_source", "groww") == "groww":
        rest = [x for x in rest if entry(x).get("g") == 1]  # a blocked Groww must not push stocks to other naming
    if fallback_for is not None:
        wanted = set(fallback_for)
        rest = [x for x in rest if x in wanted]
    if not rest:
        return msgs or ["Nothing new to look up."]
    probe = _torus_one("TCS")
    torus_ok = probe[1] == "ok"
    todo = [
        x for x in rest
        if (torus_ok and entry(x).get("t") != 1)
        or (yf is not None and want_sector(x) and entry(x).get("y") != 1)
    ]
    if not todo:
        return msgs or ["Nothing new to look up."]
    if not torus_ok:
        msgs.append(f"The Torus lookup is not usable right now ({probe[4] or 'TCS not found'}).")
        if yf is None:
            msgs.append("yfinance is not installed either, so the remaining stocks could not be looked up.")
            return msgs
        msgs.append("Using Yahoo as the fallback for stocks the main source could not classify (sector only).")
    bar = st.progress(0.0, text=f"Fallback lookup 0/{len(todo)}")
    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_lookup_one, x, torus_ok, want_sector(x)): x for x in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            if res is None:
                failed += 1
            else:
                cache[futs[fut]] = {**cache.get(futs[fut], {}), **res}
            if i % 5 == 0 or i == len(todo):
                bar.progress(i / len(todo), text=f"Fallback lookup {i}/{len(todo)}")
    bar.empty()
    _save_online_cache(cache)
    got = sum(1 for x in todo if cache.get(x, {}).get("alt_sector"))
    msgs.append(f"Fallback sources: {got} of {len(todo)} stocks got a sector, {failed} failed (retried next time).")
    return msgs


def enrich_classification(df):
    # Fill "Unknown" sector / marketcap. Values already in the data are never overwritten.
    # Marketcap: your mapping, then the official AMFI/SEBI list valid on the signal date,
    # then the Nifty lists, then the online lookup. Sector: your mapping, the Nifty lists,
    # then the online lookup (online first when "prefer online" is ticked).
    if df is None or len(df) == 0 or "symbol" not in df.columns:
        return df
    tbl, complete, _ = classification_tables()
    by_sym, _isin_map, _periods = amfi_tables()
    cuts = st.session_state.get("amfi_cuts", {})
    three = bool(st.session_state.get("cap_three", True))
    sec_map = dict(zip(tbl["symbol"], tbl["sector"]))
    cap_map = dict(zip(tbl["symbol"], tbl["marketcap"]))
    online = load_online_cache()
    over = load_overrides()
    prefer = bool(st.session_state.get("prefer_online", False))
    level = st.session_state.get("nse_level", "sector")
    source = st.session_state.get("sector_source", "groww")
    df = df.copy()
    whens = pd.to_datetime(df["date"]) if "date" in df.columns else pd.Series(pd.NaT, index=df.index)
    secs, caps = [], []
    for sym, sec, cap, when in zip(df["symbol"], df["sector"], df["marketcap"], whens):
        o_sec, o_cap = over.get(sym, ("", ""))
        if str(o_cap).startswith("#mcap:"):
            o_cap = cap_from_mcap(float(str(o_cap)[6:]), when, cuts) or ""
        on = online.get(sym, {})
        nse_sec = (on.get(level) or on.get("sector") or "") if on.get("n") == 1 else ""
        alt_sec = on.get("alt_sector", "")
        g_sec = on.get("g_sector", "")
        on_cap = on.get("cap", "")
        if _is_unknown(sec):
            nse_first = prefer or level != "sector"  # Nifty list names only match the Sector level
            if source == "groww":
                order = (o_sec, g_sec, sec_map.get(sym), nse_sec, alt_sec)
            elif nse_first:
                order = (o_sec, nse_sec, sec_map.get(sym), g_sec, alt_sec)
            else:
                order = (o_sec, sec_map.get(sym), nse_sec, g_sec, alt_sec)
            sec = "Unknown"
            for cand in order:
                if not _is_unknown(cand):
                    sec = cand
                    break
        if _is_unknown(cap) or cap in (NOT_IN_INDEX, NOT_IN_AMFI):
            if by_sym:
                cap = NOT_IN_AMFI
            elif complete and len(tbl) > 0:
                cap = NOT_IN_INDEX
            else:
                cap = "Unknown"
            a_cap = amfi_cap(by_sym, sym, when) if by_sym else None
            if prefer and not a_cap:
                order = (o_cap, on_cap, cap_map.get(sym))
            else:
                order = (o_cap, a_cap, cap_map.get(sym), on_cap)
            for cand in order:
                if not _is_unknown(cand):
                    cap = cand
                    break
        if three and cap in ("Microcap", NOT_IN_INDEX, NOT_IN_AMFI):
            cap = "Smallcap"  # SEBI: everything outside the top 250 is Smallcap
        secs.append(sec)
        caps.append(cap)
    df["sector"] = secs
    df["marketcap"] = caps
    return df


def classification_panel(raw_df):
    tbl, complete, msg = classification_tables()
    for m in st.session_state.pop("lookup_msgs", []):
        st.info(m)
    pool = []
    fallback_list = []
    n_missing_amfi = 0
    if raw_df is not None and len(raw_df):
        u = raw_df.drop_duplicates("symbol")
        n = len(u)
        unknown_sec = [x for x, v in zip(u["symbol"], u["sector"]) if _is_unknown(v)]
        n_cap = int((~u["marketcap"].map(_is_unknown)).sum())
        n_out = int(u["marketcap"].isin([NOT_IN_INDEX, NOT_IN_AMFI]).sum())
        st.caption(
            f"Sector known for {n - len(unknown_sec)} of {n} stocks. Marketcap known for {n_cap}"
            f" ({n_out} without a real category)."
        )
        cache = load_online_cache()
        amfi_on = bool(amfi_tables()[0])
        n_missing_amfi = sum(1 for x in u["symbol"] if x not in amfi_tables()[0]) if amfi_on else 0
        if st.session_state.get("sector_source", "groww") == "groww":
            pool = [x for x in u["symbol"] if _needs_lookup(cache.get(x, {}))]
        elif st.session_state.get("prefer_online", False):
            pool = [x for x in u["symbol"] if cache.get(x, {}).get("n") != 1]
        else:
            pool = [
                x for x, sv, cv in zip(u["symbol"], u["sector"], u["marketcap"])
                if (
                    _is_unknown(sv)
                    or (cache.get(x, {}).get("alt_sector") and cache.get(x, {}).get("n") != 1)
                    or (not amfi_on and cv in (NOT_IN_INDEX, NOT_IN_AMFI, "Unknown"))
                )
                and _needs_lookup(cache.get(x, {}))
            ]
        fb = set(unknown_sec)
        if not amfi_on:
            fb |= {x for x, cv in zip(u["symbol"], u["marketcap"]) if cv in (NOT_IN_INDEX, NOT_IN_AMFI, "Unknown")}
        fallback_list = sorted(fb)
        unknown_list = unknown_sec
    else:
        unknown_list = []
    st.caption(msg)
    st.checkbox(
        "Three marketcap groups only: Largecap, Midcap, Smallcap", value=True, key="cap_three",
        help="SEBI rule: the 100 biggest companies are Largecap, ranks 101 to 250 are Midcap, everything else "
        "is Smallcap. Off shows the detail (Microcap, and stocks missing from the lists).",
    )
    by_sym, _isin_map, periods = amfi_tables()
    if periods:
        when_txt = ", ".join(pd.Timestamp(p).strftime("%d %b %Y") for p in periods)
        st.caption(
            f"Marketcap: official AMFI/SEBI lists (six months ended {when_txt}; {len(by_sym)} NSE stocks). "
            "Each signal uses the newest list published before its date; Large = top 100, Mid = 101-250, "
            "Small = the rest."
        )
        cuts_now = st.session_state.get("amfi_cuts", {})
        if cuts_now:
            big, mid = cuts_now[max(cuts_now)]
            st.caption(
                f"Latest list: Largecap = market cap of about {inr(big)} crore and more (top 100), "
                f"Midcap = {inr(mid)} to {inr(big)} crore (101 to 250), Smallcap = below {inr(mid)} crore."
            )
        if st.session_state.get("cap_three", True) and n_missing_amfi:
            st.caption(
                f"{n_missing_amfi} of your stocks are not in the AMFI list and count as Smallcap (everything "
                "outside the top 250 is Smallcap). ETFs and brand-new listings can be wrong, fix them in your own mapping."
            )
    else:
        st.caption(
            "No AMFI market-cap list loaded. Upload the 'Average Market Capitalization' Excel from AMFI "
            "below, or drop it next to the app. The Nifty index lists are used meanwhile."
        )
    ups = st.file_uploader(
        "AMFI average market-cap Excel (one or more half-yearly files)", type=["xlsx"],
        accept_multiple_files=True, key="amfi_up",
        help="Upload older half-yearly files too and every signal gets the category that applied on its own date.",
    )
    done = st.session_state.setdefault("amfi_done", set())
    changed = False
    for f in ups or []:
        key = (f.name, f.size)
        if key in done:
            continue
        try:
            save_amfi(parse_amfi_excel(f, f.name))
            done.add(key)
            changed = True
        except Exception as e:
            st.error(f"{f.name}: {e}")
    if changed:
        st.session_state.pop("amfi_pack", None)
        st.rerun()
    st.caption(
        "Fallback when a stock is missing from the AMFI list: Nifty index membership (Nifty 100 = Largecap, "
        "Midcap 150, Smallcap 250, Microcap 250). Sector = NSE industry. "
        "Files used: " + ", ".join(IDX_FILES) + " (from niftyindices.com)."
    )
    st.radio(
        "Sector source", ["groww", "nse"], key="sector_source",
        format_func=lambda k: {"groww": "Groww (one naming for every stock, also old ones)",
                               "nse": "NSE classification + Nifty lists"}[k],
        help="Groww gives every stock the same set of industry names, so charts by sector are consistent. "
        "NSE names are the official ones but need NSE to answer.",
    )
    nse_mode = st.session_state.get("sector_source", "groww") == "nse"
    if nse_mode:
        st.selectbox(
            "NSE classification level", list(NSE_LEVELS), format_func=lambda k: NSE_LEVELS[k], key="nse_level",
            help="Which of NSE's four levels is shown as Sector. Only the first matches the Nifty list names; "
            "for the others tick the checkbox below so all names come from NSE.",
        )
        st.checkbox(
            "Prefer the online names for every stock", key="prefer_online",
            help="Off: Nifty list names first, online only for stocks the lists do not cover. "
            "On: online sector and market cap are used wherever they exist, so the names come from one source.",
        )
    if pool:
        src_label = "NSE" if st.session_state.get("sector_source", "groww") == "nse" else "Groww"
        if st.button(f"Look up {len(pool)} stocks online ({src_label} sector)", width="stretch"):
            st.session_state["lookup_msgs"] = lookup_online(pool, fallback_for=fallback_list)
            st.rerun()
        if st.session_state.get("sector_source", "groww") == "groww":
            st.caption(
                "Groww's company data is fetched for each stock (search, then company details, matched by ISIN so a "
                "similar name cannot be picked), about 0.5 s per stock. Stocks Groww cannot classify go to "
                "Torus / Yahoo. Answers are saved in online_classification_cache.json."
            )
        else:
            st.caption(
                "NSE's own classification is fetched first (one request per stock, about 0.4 s each, best from your "
                "own PC; stops by itself if NSE refuses). Stocks NSE cannot classify go to Torus / Yahoo. "
                "Answers are saved in online_classification_cache.json."
            )
    if unknown_list:
        st.download_button(
            "⬇️ Stocks without a sector (fill in and upload)",
            pd.DataFrame({"Symbol": unknown_list, "Sector": "", "Marketcap": ""}).to_csv(index=False),
            "missing_classification.csv", width="stretch",
        )
    st.file_uploader(
        "Your own mapping (CSV: Symbol, Sector, Marketcap)", type="csv", key="map_up",
        help="Also read automatically from classification_overrides.csv next to the app.",
    )
    if st.button("🔄 Reload Nifty lists", width="stretch"):
        st.session_state.pop("class_pack", None)
        if CLASS_CACHE.exists():
            CLASS_CACHE.unlink()
        st.rerun()


# ------------------------------------------------------------------ sidebar
PAGES = {
    "Overview": "🧭", "Trades": "📋", "Statistics": "📊", "Metrics": "🧮",
    "Charts": "📉", "Portfolio": "💼", "Insights": "🔬", "Data checks": "🛡️",
}

with st.sidebar:
    st.markdown("## 📈 Signal Performance")
    view = st.radio(
        "Navigate", list(PAGES), format_func=lambda p: f"{PAGES[p]}  {p}",
        label_visibility="collapsed",
    )
    st.divider()
    source = st.radio("Signals from", ["Historical scan (page 2)", "Upload CSV"])
    raw = None
    if source == "Upload CSV":
        up = st.file_uploader("Signals CSV", type="csv", help="Columns: Date, Symbol (Marketcap, Sector optional)")
        if up is not None:
            raw = load_csv(up)
    else:
        raw = raw_from_scan()

    raw_orig = raw  # untouched copy: results keep the original values, enrichment happens when showing
    if raw is not None:
        raw = enrich_classification(raw)
    cap_options = sorted(raw["marketcap"].unique()) if raw is not None else []
    with st.expander("⚙️ Settings", expanded=True):
        mode = st.radio("Horizon counted in", ["Trading days", "Calendar days"], horizontal=True)
        s1, s2 = st.columns(2)
        sl = s1.number_input("Stop-loss %", min_value=0.5, max_value=50.0, value=5.0, step=0.5)
        tg = s2.number_input("Target %", min_value=0.5, max_value=200.0, value=10.0, step=0.5)
        cap = st.multiselect("Marketcap", cap_options, default=cap_options)
        guard_thr = st.number_input(
            "Split guard: flag 1-day moves beyond +/- %", min_value=20.0, max_value=90.0,
            value=40.0, step=5.0,
            help="A one-day move this large is almost always a split or bonus, not a real move.",
        )
        drop_flagged = st.checkbox(
            "Exclude flagged trades", value=True,
            help="Removes trades whose indicators or returns are likely distorted by a split.",
        )
    run = st.button("▶  Run analysis", type="primary", width="stretch")
    status = st.empty()

# ------------------------------------------------------------------ empty state
if raw is None:
    st.title("📈 Signal Performance")
    st.caption("How did every signal perform after entry: returns, win rates, risk and index alpha.")
    if source == "Historical scan (page 2)":
        st.info(
            "No signals in this session yet. Open **Historical Signals** (page 2), run the scan, "
            "then come back here. Or switch to *Upload CSV* in the sidebar."
        )
    else:
        with st.container(border=True):
            st.markdown("**Expected CSV format** (Marketcap and Sector are optional)")
            st.dataframe(pd.read_csv(StringIO(TEMPLATE_CSV)), width="stretch", hide_index=True)
            st.download_button("⬇️ Download template", TEMPLATE_CSV, "signals_template.csv")
    st.stop()

_keep = raw["marketcap"].isin(cap).values
raw = raw[_keep].reset_index(drop=True)
raw_orig = raw_orig[_keep].reset_index(drop=True)
if raw.empty:
    st.warning("No signals match the Marketcap filter.")
    st.stop()

if not load_price_store():
    st.warning(
        "No price cache found next to the app (groww_price_cache_*.pkl). Run the scan on page 2 "
        "first. Missing symbols will be downloaded one by one, which is slow."
    )

if run:
    st.session_state["t3_res"] = build(raw_orig, mode, sl, tg)
    st.session_state["t3_mode"] = mode
    st.session_state["t3_sl"] = sl
    st.session_state["t3_tg"] = tg
    st.session_state["t3_cap"] = list(cap)

if "t3_res" not in st.session_state:
    status.info("Ready. Click **Run analysis**.")
    st.title("📈 Signal Performance")
    st.info(f"{len(raw)} signals loaded. Click **▶ Run analysis** in the sidebar.")
    st.stop()

res_all = enrich_classification(attach_market(st.session_state["t3_res"]))
_events = split_events(_store_sig(), float(guard_thr))
_gf = guard_flags(res_all, _events)
res_all = res_all.assign(guard_flag=_gf["flag"].values, guard_event=_gf["event"].values)
n_flagged = int((res_all["guard_flag"] != "").sum())
res = (res_all[res_all["guard_flag"] == ""] if drop_flagged else res_all).reset_index(drop=True)
guard_note = ""
if n_flagged:
    guard_note = (
        f" · split guard flagged <b>{n_flagged}</b> "
        f"({'excluded' if drop_flagged else 'kept'})"
    )
if res.empty:
    st.title("📈 Signal Performance")
    st.warning("Every signal was excluded by the split guard. Untick 'Exclude flagged trades'.")
    st.stop()
used_mode = st.session_state["t3_mode"]
used_sl = st.session_state["t3_sl"]
used_tg = st.session_state["t3_tg"]
used_cap = st.session_state.get("t3_cap", cap)
ret_cols = [f"ret_{n}%" for n in HORIZONS if f"ret_{n}%" in res.columns]

if (mode, sl, tg, sorted(cap)) != (used_mode, used_sl, used_tg, sorted(used_cap)):
    status.warning("Settings changed. Click **Run analysis** to apply.")
else:
    status.success(f"{len(res)} signals analysed")

if not ret_cols:
    st.title("📈 Signal Performance")
    st.warning(
        "No signal has reached any horizon yet, or no price data was found for these symbols."
    )
    st.stop()


# ------------------------------------------------------------------ helpers
def header(title, sub):
    st.title(title)
    st.caption(sub)
    n_ok = int(res["entry_price"].notna().sum()) if "entry_price" in res.columns else 0
    asof = ""
    if "cmp_date" in res.columns and res["cmp_date"].notna().any():
        asof = f" · prices as of <b>{pd.to_datetime(res['cmp_date']).max():%d-%b-%Y}</b>"
    _strat = st.session_state.get("scan_strategy")
    strat_txt = f" · strategy <b>{_strat}</b>" if _strat else ""
    st.markdown(
        f"<div class='strip'><b>{len(res)}</b> signals · <b>{n_ok}</b> with price data · "
        f"horizons in <b>{used_mode.lower()}</b> · SL <b>{used_sl:g}%</b> · "
        f"Target <b>{used_tg:g}%</b>{asof}{guard_note}{strat_txt}</div>",
        unsafe_allow_html=True,
    )


def show(chart, where=st):
    where.altair_chart(
        chart.configure_axis(
            gridColor=GRAY, gridOpacity=0.2, domain=False, tickSize=0, labelPadding=6
        ).configure_view(strokeWidth=0),
        width="stretch",
    )


RULE_KEYS = [None, "sl", "tg", "sltg"]


def rule_labels():
    return ["None", f"Stop-loss {used_sl:g}%", f"Target {used_tg:g}%", "SL + Target"]


def exit_rule(key):
    lab = st.radio("Exit rule", rule_labels(), horizontal=True, key=f"r_{key}")
    return RULE_KEYS[rule_labels().index(lab)]


def pick_rule(key):
    c1, c2 = st.columns([1, 3])
    n = c1.selectbox("Horizon (days)", HORIZONS, index=2, key=f"h_{key}")
    with c2:
        sc = exit_rule(key)
    return n, sc


def trade_table(n, sc):
    ec = f"ret_{n}%" if sc is None else f"x_end_{sc}_{n}%"
    if ec not in res.columns:
        return pd.DataFrame()
    xc = f"end_{n}" if sc is None else f"x_exit_{sc}_{n}"
    if xc not in res.columns:
        xc = f"end_{n}"
    t = pd.DataFrame(
        {
            "date": pd.to_datetime(res["date"]), "symbol": res["symbol"],
            "sector": res["sector"], "marketcap": res["marketcap"],
            "ret": res[ec], "mae": res[f"mae_{n}%"],
            "entry_date": res["entry_date"], "end": res[f"end_{n}"], "exit": res[xc],
            "entry_price": res["entry_price"],
        }
    )
    for fc in res.columns:
        if fc.startswith("f_"):
            t[fc] = res[fc]
    return t.dropna(subset=["ret"]).sort_values("date").reset_index(drop=True)


def metrics(s):
    g, l = s[s > 0], s[s < 0]
    pf = g.sum() / abs(l.sum()) if len(l) else np.inf
    cum = pd.concat([pd.Series([0.0]), s.cumsum().reset_index(drop=True)], ignore_index=True)
    dd = (cum - cum.cummax()).min()
    streak = best = 0
    for v in s:
        streak = streak + 1 if v < 0 else 0
        best = max(best, streak)
    return {
        "trades": len(s),
        "win": len(g) / (len(g) + len(l)) * 100 if len(g) + len(l) else np.nan,
        "expectancy": s.mean(), "median": s.median(), "pf": pf,
        "avg_gain": g.mean() if len(g) else np.nan,
        "avg_loss": l.mean() if len(l) else np.nan,
        "max_dd": dd, "streak": best,
    }


def fmt_pct(v, plus=False):
    return "-" if pd.isna(v) else (f"{v:+.1f}%" if plus else f"{v:.1f}%")


@st.cache_data(ttl=3600, show_spinner=False)
def get_bench(ticker, start):
    if yf is None:
        return None
    try:
        df = yf.download(ticker, start=start, progress=False, auto_adjust=False)
    except Exception:
        return None
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    s = df["Close"].dropna()
    s.index = pd.to_datetime(s.index).tz_localize(None)
    return s


# ------------------------------------------------------------------ view: Trades
# keep the Overview holding period when you leave that screen and come back
if "ov_hz" in st.session_state:
    st.session_state["ov_hz"] = st.session_state["ov_hz"]

# ------------------------------------------------------------------ view: Overview
if view == "Overview":
    header("🧭 Overview", "The short answer: does this setup work, and how much should we trust it?")
    avail = [n_ for n_ in HORIZONS if f"ret_{n_}%" in res.columns]
    if st.session_state.get("ov_hz") not in avail:
        # first visit (or the data changed): set the starting value here, not through the widget
        st.session_state["ov_hz"] = 15 if 15 in avail else avail[len(avail) // 2]
    hz = st.radio(
        "Holding period", avail, horizontal=True, format_func=lambda d_: f"{d_} days", key="ov_hz",
        help="Every number and check on this page uses the period you pick here.",
    )
    t = trade_table(hz, None)
    if t.empty:
        st.warning("No trades with data yet.")
        st.stop()
    N = len(t)
    m = metrics(t["ret"])
    half = N // 2
    h1, h2 = t.iloc[:half]["ret"].mean(), t.iloc[half:]["ret"].mean()
    port = run_portfolio(make_paths(t), 1000000.0, 10, 0.3, False)
    share_flagged = n_flagged / max(len(res_all), 1) * 100

    k = st.columns(4)
    k[0].metric("Trades analysed", N)
    k[1].metric(f"Average return after {hz} days", fmt_pct(m["expectancy"], True))
    k[2].metric("Win rate", fmt_pct(m["win"]))
    if port is not None:
        k[3].metric("Portfolio return", fmt_pct(port["total_pct"], True),
                    delta=f"max drawdown {port['max_dd_pct']:.1f}%", delta_color="off")
    else:
        k[3].metric("Portfolio return", "-")

    checks = []
    if N >= 100:
        checks.append(("ok", "Sample size", f"{N} trades is a reasonable sample."))
    elif N >= 30:
        checks.append(("warn", "Sample size", f"Only {N} trades. Treat the numbers as a rough guide."))
    else:
        checks.append(("bad", "Sample size", f"Just {N} trades. Too few to conclude anything."))

    if m["expectancy"] > 0:
        checks.append(("ok", "Edge", f"The average trade made {m['expectancy']:+.1f}% in {hz} days (win rate {fmt_pct(m['win'])})."))
    else:
        checks.append(("bad", "Edge", f"The average trade lost {abs(m['expectancy']):.1f}% in {hz} days."))

    if pd.notna(h1) and pd.notna(h2):
        if h1 > 0 and h2 > 0:
            checks.append(("ok", "Consistency", f"Both halves of the period made money ({h1:+.1f}% then {h2:+.1f}% per trade)."))
        elif h1 > 0 or h2 > 0:
            checks.append(("warn", "Consistency", f"Only one half of the period made money ({h1:+.1f}% then {h2:+.1f}% per trade). The edge may depend on the market phase."))
        else:
            checks.append(("bad", "Consistency", f"Neither half made money ({h1:+.1f}% then {h2:+.1f}%)."))

    if share_flagged < 2:
        checks.append(("ok", "Data quality", f"{n_flagged} trade(s) flagged by the split guard ({share_flagged:.1f}%)."))
    elif share_flagged < 10:
        checks.append(("warn", "Data quality", f"{n_flagged} trades ({share_flagged:.0f}%) touch a split-like price jump. See the Data checks page."))
    else:
        checks.append(("bad", "Data quality", f"{n_flagged} trades ({share_flagged:.0f}%) touch a split-like jump. Prices may be unadjusted."))

    if port is not None:
        ratio = port["total_pct"] / abs(port["max_dd_pct"]) if port["max_dd_pct"] < 0 else np.inf
        if port["total_pct"] > 0 and ratio >= 1:
            checks.append(("ok", "Real-account view", f"Max 10 positions, 0.3% costs: {port['total_pct']:+.1f}% return against a {port['max_dd_pct']:.1f}% worst drop."))
        elif port["total_pct"] > 0:
            checks.append(("warn", "Real-account view", f"The portfolio made {port['total_pct']:+.1f}% but suffered a {port['max_dd_pct']:.1f}% drop on the way."))
        else:
            checks.append(("bad", "Real-account view", f"With costs and a position limit the portfolio lost {abs(port['total_pct']):.1f}%."))

    bad_n = sum(1 for c_ in checks if c_[0] == "bad")
    warn_n = sum(1 for c_ in checks if c_[0] == "warn")
    if bad_n:
        st.error(f"{bad_n} red flag(s). Do not rely on these results yet.")
    elif warn_n:
        st.warning(f"No red flags, but {warn_n} caution(s). Read them before trusting the numbers.")
    else:
        st.success("All checks passed. Still paper-trade it before risking money.")

    icons = {"ok": "✅", "warn": "⚠️", "bad": "❌"}
    with st.container(border=True):
        st.markdown("**Confidence check**")
        for lvl, title, text in checks:
            st.markdown(f"{icons[lvl]} **{title}**: {text}")

    if port is not None:
        with st.container(border=True):
            st.markdown("**If you had traded it** (Rs 10,00,000, Rs 1,00,000 per signal, max 10 open, 0.3% costs)")
            plot_equity(port, 1000000.0, drawdown=False)

    with st.expander("Where to look next"):
        st.markdown(
            "- **Portfolio**: change capital, position limit and costs.\n"
            "- **Insights**: what winners had in common (volume, trend, market health).\n"
            "- **Data checks**: split or bonus events that can distort results.\n"
            "- **Statistics / Metrics / Charts**: the detailed tracker pages."
        )

elif view == "Trades":
    header("📋 Trades", "Entry vs forward returns for every signal.")

    cols = st.columns(len(ret_cols))
    for col, rc in zip(cols, ret_cols):
        s = res[rc].dropna()
        col.metric(
            f"{rc[4:-1]}-day avg", f"{s.mean():+.2f}%" if len(s) else "NA",
            f"Win rate {(s > 0).mean() * 100:.0f}%" if len(s) else None,
        )

    ov = pd.DataFrame(
        {
            "Horizon": [rc[4:-1] for rc in ret_cols],
            "Avg": [res[rc].mean() for rc in ret_cols],
            "Win": [(res[rc].dropna() > 0).mean() * 100 for rc in ret_cols],
        }
    )
    order = ov["Horizon"].tolist()
    o1, o2 = st.columns(2)
    with o1.container(border=True):
        st.markdown("**Average return by horizon**")
        b = alt.Chart(ov).encode(
            x=alt.X("Horizon:O", title="Days", sort=order, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Avg:Q", title="Avg return %"),
        )
        show(
            b.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                color=alt.condition(alt.datum.Avg >= 0, alt.value(BLUE), alt.value(RED)),
                tooltip=["Horizon", alt.Tooltip("Avg:Q", format=".2f")],
            )
            + b.mark_text(dy=-8, fontSize=11).encode(text=alt.Text("Avg:Q", format="+.1f"))
        )
    with o2.container(border=True):
        st.markdown("**Win rate by horizon**")
        b = alt.Chart(ov).encode(
            x=alt.X("Horizon:O", title="Days", sort=order, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Win:Q", title="Win rate %", scale=alt.Scale(domain=[0, 100])),
        )
        half_line = (
            alt.Chart(pd.DataFrame({"y": [50]}))
            .mark_rule(color=GRAY, strokeDash=[4, 4]).encode(y="y:Q")
        )
        show(
            b.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, color=BLUE).encode(
                tooltip=["Horizon", alt.Tooltip("Win:Q", format=".0f")]
            )
            + b.mark_text(dy=-8, fontSize=11).encode(text=alt.Text("Win:Q", format=".0f"))
            + half_line
        )

    st.subheader("Detail")
    with st.expander("🔎 Filters"):
        f1, f2 = st.columns(2)
        q = f1.text_input("Symbol contains")
        secs = f2.multiselect("Sector", sorted(res["sector"].dropna().unique()))
    show_cols = [
        c for c in res.columns
        if not c.startswith(("max_", "x_", "mae_", "end_", "f_", "guard_event")) and c not in ("entry_date", "cmp_date")
    ]
    d = res[show_cols]
    if q:
        d = d[d["symbol"].str.contains(q.strip().upper(), na=False)]
    if secs:
        d = d[d["sector"].isin(secs)]
    st.caption(f"Showing {len(d)} of {len(res)} signals")
    fmt = {c: "{:+.2f}%" for c in ret_cols}
    fmt.update(
        {c: "{:.2f}" for c in d.columns if c.startswith("price_") or c in ("CMP", "entry_price")}
    )
    st.dataframe(
        d.style.map(color, subset=ret_cols).format(fmt, na_rep="-"),
        width="stretch", height=480, hide_index=True,
    )

    t1, t2 = st.tabs(["By Marketcap", "By Sector"])
    t1.dataframe(
        res.groupby("marketcap")[ret_cols].mean().round(2).style.map(color), width="stretch"
    )
    t2.dataframe(
        res.groupby("sector")[ret_cols].mean().round(2).style.map(color), width="stretch"
    )
    st.download_button(
        "⬇️ Download result CSV", res.to_csv(index=False).encode(), "signal_results.csv"
    )

# ------------------------------------------------------------------ view: Statistics
elif view == "Statistics":
    header("📊 Statistics", "Gain/loss counts, win rates and annualised ROI, same layout as your sheet.")
    sc = exit_rule("s")
    p_end, p_max = ("ret_", "max_") if sc is None else (f"x_end_{sc}_", f"x_max_{sc}_")
    days_in_year = 365

    def block(prefix):
        data = {}
        for n in HORIZONS:
            c = f"{prefix}{n}%"
            s = res[c].dropna() if c in res.columns else pd.Series(dtype=float)
            g, l = int((s > 0).sum()), int((s < 0).sum())
            data[n] = {
                "Gain Count": g,
                "Loss Count": l,
                "Win Rate": f"{g / (g + l) * 100:.0f}%" if g + l else "-",
                "ROI": f"{s.mean() * days_in_year / n:.0f}%" if len(s) else "-",
                "Avg": f"{s.mean():.2f}%" if len(s) else "-",
            }
        return pd.DataFrame(data)

    end_df, max_df = block(p_end), block(p_max)

    table = pd.concat(
        {
            "End Price": end_df.loc[["Gain Count", "Loss Count", "Win Rate", "Avg"]],
            "Max": max_df.loc[["Gain Count", "Loss Count", "Win Rate", "Avg"]],
            "Annualised ROI": pd.DataFrame(
                {"End Price": end_df.loc["ROI"], "Max": max_df.loc["ROI"]}
            ).T,
        }
    )
    table.columns = [str(c) for c in table.columns]
    table = table.astype(str)
    with st.container(border=True):
        st.dataframe(table, width="stretch", height=460)
    with st.expander("ℹ️ How to read this"):
        st.write(
            f"Horizon = {used_mode.lower()} after entry · Entry = close on signal day (or next "
            f"trading day) · End Price = close at horizon · Max = highest High inside the window · "
            f"Annualised ROI = average return × {days_in_year} / horizon"
            + (
                ""
                if sc is None
                else f" · SL {used_sl:g}% checked on daily Low, Target {used_tg:g}% on daily High; "
                "if both are touched the same day, SL is assumed to hit first"
            )
        )

    wr = pd.DataFrame(
        {
            "Horizon": [str(n) for n in HORIZONS],
            "Win": [
                float(end_df.loc["Win Rate", n].rstrip("%"))
                if end_df.loc["Win Rate", n] != "-" else 0
                for n in end_df.columns
            ],
        }
    )
    with st.container(border=True):
        st.markdown("**Win rate by horizon (End Price)**")
        b = alt.Chart(wr).encode(
            x=alt.X("Horizon:O", title="Days", sort=[str(n) for n in HORIZONS],
                    axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Win:Q", title="Win rate %", scale=alt.Scale(domain=[0, 100])),
        )
        half_line = (
            alt.Chart(pd.DataFrame({"y": [50]}))
            .mark_rule(color=GRAY, strokeDash=[4, 4]).encode(y="y:Q")
        )
        show(
            b.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, color=BLUE).encode(
                tooltip=["Horizon", alt.Tooltip("Win:Q", format=".0f")]
            )
            + b.mark_text(dy=-8, fontSize=11).encode(text=alt.Text("Win:Q", format=".0f"))
            + half_line
        )

    # ---- benchmark comparison
    st.divider()
    st.subheader("📐 Benchmark comparison")
    st.caption(
        "Plain End Price return (no exit rules) vs the index over the same entry-to-exit dates "
        "of every trade. **Alpha** = stock return − index return."
    )

    bench_opts = {
        "Nifty 50": "^NSEI", "Nifty Smallcap 250": "NIFTYSMLCAP250.NS",
        "Nifty Midcap 100": "NIFTY_MIDCAP_100.NS", "Custom ticker": "",
    }
    avail_h = [n for n in HORIZONS if f"ret_{n}%" in res.columns]

    with st.container(border=True):
        k1, k2, k3 = st.columns([2, 2, 1])
        bchoice = k1.selectbox("Benchmark", list(bench_opts))
        bticker = k2.text_input(
            "Yahoo ticker", value=bench_opts[bchoice] or "^NSEI",
            disabled=bchoice != "Custom ticker", key=f"bt_{bchoice}",
        )
        sel_h = (
            k3.selectbox("Horizon (days)", avail_h, index=min(2, len(avail_h) - 1))
            if avail_h else None
        )
        go_bench = st.toggle("Compare with benchmark", value=True)

    if go_bench and avail_h:
        start = (
            pd.to_datetime(res["entry_date"]).min() - pd.Timedelta(days=10)
        ).strftime("%Y-%m-%d")
        bser = get_bench(bticker, start)
        if bser is None:
            st.warning(
                f"Couldn't fetch {bticker} from Yahoo. Check the ticker or pick another benchmark."
            )
        else:
            frames, summary = {}, []
            for n in avail_h:
                d = res[["date", "symbol", "entry_date", f"end_{n}", f"ret_{n}%"]].dropna()
                if d.empty:
                    continue
                i0 = pd.DatetimeIndex(pd.to_datetime(d["entry_date"]))
                i1 = pd.DatetimeIndex(pd.to_datetime(d[f"end_{n}"]))
                bret = (bser.asof(i1).values / bser.asof(i0).values - 1) * 100
                f = pd.DataFrame(
                    {
                        "date": pd.to_datetime(d["date"]).values,
                        "symbol": d["symbol"].values,
                        "Stock": d[f"ret_{n}%"].values,
                        "Index": bret,
                    }
                )
                f = f.dropna().sort_values("date").reset_index(drop=True)
                if f.empty:
                    continue
                f["Alpha"] = f["Stock"] - f["Index"]
                frames[n] = f
                summary.append(
                    {
                        "Horizon": str(n), "Stock": f["Stock"].mean(),
                        "Index": f["Index"].mean(), "Alpha": f["Alpha"].mean(),
                        "Beat %": (f["Alpha"] > 0).mean() * 100, "Trades": len(f),
                    }
                )

            if not frames:
                st.info("Not enough completed trades to compare yet.")
            else:
                sm = pd.DataFrame(summary)
                h = sel_h if sel_h in frames else list(frames)[0]
                f = frames[h]

                st.markdown(f"##### {h}-day horizon vs {bchoice}")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Avg stock return", fmt_pct(f["Stock"].mean(), True))
                m2.metric(f"Avg {bchoice}", fmt_pct(f["Index"].mean(), True))
                m3.metric(
                    "Alpha (avg)", fmt_pct(f["Alpha"].mean(), True),
                    delta=f"{f['Alpha'].mean():+.1f} pts", delta_color="normal",
                )
                m4.metric(
                    "Trades beating index", f"{(f['Alpha'] > 0).mean() * 100:.0f}%",
                    delta=f"{(f['Alpha'] > 0).sum()} of {len(f)}", delta_color="off",
                )

                t_h, t_t, t_o, t_d = st.tabs(
                    ["📊 By horizon", "🔵 Trade by trade", "📈 Alpha over time", "🧾 Table"]
                )

                with t_h:
                    long = sm.melt(
                        id_vars="Horizon", value_vars=["Stock", "Index"],
                        var_name="Series", value_name="Avg return %",
                    )
                    order = [str(n) for n in frames]
                    g1, g2 = st.columns(2)
                    g1.markdown("**Average return: stocks vs index**")
                    show(
                        alt.Chart(long).mark_bar(
                            cornerRadiusTopLeft=3, cornerRadiusTopRight=3
                        ).encode(
                            x=alt.X("Horizon:O", title="Days", sort=order,
                                    axis=alt.Axis(labelAngle=0)),
                            xOffset=alt.XOffset("Series:N"),
                            y=alt.Y("Avg return %:Q"),
                            color=alt.Color(
                                "Series:N", title=None,
                                scale=alt.Scale(domain=["Stock", "Index"], range=[BLUE, GRAY]),
                            ),
                            tooltip=["Horizon", "Series",
                                     alt.Tooltip("Avg return %:Q", format=".2f")],
                        ),
                        g1,
                    )

                    sm["Side"] = np.where(sm["Alpha"] >= 0, "Gain", "Loss")
                    g2.markdown("**Alpha by horizon (points)**")
                    abase = alt.Chart(sm).encode(
                        x=alt.X("Horizon:O", title="Days", sort=order,
                                axis=alt.Axis(labelAngle=0)),
                        y=alt.Y("Alpha:Q", title="Alpha %"),
                    )
                    show(
                        abase.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                            color=alt.Color(
                                "Side:N", legend=None,
                                scale=alt.Scale(domain=["Gain", "Loss"], range=[GREEN, RED]),
                            ),
                            tooltip=["Horizon", alt.Tooltip("Alpha:Q", format=".2f"),
                                     alt.Tooltip("Beat %:Q", format=".0f"), "Trades"],
                        )
                        + abase.mark_text(dy=-8, fontSize=11).encode(
                            text=alt.Text("Alpha:Q", format="+.1f")
                        ),
                        g2,
                    )

                with t_t:
                    f["Result"] = np.where(f["Alpha"] > 0, "Beat index", "Lagged index")
                    lim = float(max(abs(f["Stock"]).max(), abs(f["Index"]).max())) * 1.05
                    diag = pd.DataFrame({"x": [-lim, lim], "y": [-lim, lim]})
                    st.markdown(
                        "**Each dot = one trade.** Above the dashed line the stock beat the index."
                    )
                    dots = alt.Chart(f).mark_circle(size=70, opacity=0.75).encode(
                        x=alt.X("Index:Q", title=f"{bchoice} return %",
                                scale=alt.Scale(domain=[-lim, lim])),
                        y=alt.Y("Stock:Q", title="Stock return %",
                                scale=alt.Scale(domain=[-lim, lim])),
                        color=alt.Color(
                            "Result:N", title=None,
                            scale=alt.Scale(domain=["Beat index", "Lagged index"],
                                            range=[GREEN, RED]),
                        ),
                        tooltip=["symbol", alt.Tooltip("date:T", format="%d-%b-%Y"),
                                 alt.Tooltip("Stock:Q", format="+.1f"),
                                 alt.Tooltip("Index:Q", format="+.1f"),
                                 alt.Tooltip("Alpha:Q", format="+.1f")],
                    )
                    line45 = alt.Chart(diag).mark_line(strokeDash=[5, 4], color=GRAY).encode(
                        x="x:Q", y="y:Q"
                    )
                    show(line45 + dots)

                with t_o:
                    f["Cumulative alpha"] = f["Alpha"].cumsum()
                    f["Trade #"] = range(1, len(f) + 1)
                    st.markdown(
                        "**Cumulative alpha** (sum of trade alpha, by signal date). "
                        "Rising = you keep beating the index."
                    )
                    area = alt.Chart(f).mark_area(
                        color=BLUE, opacity=0.15, line={"color": BLUE, "strokeWidth": 2}
                    ).encode(
                        x=alt.X("Trade #:Q"),
                        y=alt.Y("Cumulative alpha:Q", title="Cumulative alpha %"),
                        tooltip=["symbol", alt.Tooltip("date:T", format="%d-%b-%Y"),
                                 alt.Tooltip("Alpha:Q", format="+.1f"),
                                 alt.Tooltip("Cumulative alpha:Q", format=".1f")],
                    )
                    zero = (
                        alt.Chart(pd.DataFrame({"y": [0]}))
                        .mark_rule(color=GRAY, strokeDash=[4, 4]).encode(y="y:Q")
                    )
                    show(zero + area)

                    f["Side"] = np.where(f["Alpha"] >= 0, "Gain", "Loss")
                    st.markdown("**Alpha of each trade**")
                    show(
                        alt.Chart(f).mark_bar().encode(
                            x=alt.X("Trade #:O", axis=None),
                            y=alt.Y("Alpha:Q", title="Alpha %"),
                            color=alt.Color(
                                "Side:N", legend=None,
                                scale=alt.Scale(domain=["Gain", "Loss"], range=[GREEN, RED]),
                            ),
                            tooltip=["symbol", alt.Tooltip("date:T", format="%d-%b-%Y"),
                                     alt.Tooltip("Alpha:Q", format="+.1f")],
                        ).properties(height=180)
                    )

                with t_d:
                    tbl = sm.set_index("Horizon")[["Stock", "Index", "Alpha", "Beat %", "Trades"]]
                    tbl = tbl.rename(
                        columns={
                            "Stock": "Avg stock return",
                            "Index": f"Avg {bchoice} return",
                            "Alpha": "Alpha (avg)",
                            "Beat %": "Trades beating index",
                        }
                    ).T
                    st.dataframe(
                        tbl.style.format(lambda v: "-" if pd.isna(v) else f"{v:.2f}"),
                        width="stretch",
                    )
                    with st.expander(f"All {h}-day trades"):
                        st.dataframe(
                            f[["date", "symbol", "Stock", "Index", "Alpha"]]
                            .assign(date=f["date"].dt.date)
                            .style.map(color, subset=["Alpha"])
                            .format({"Stock": "{:.2f}%", "Index": "{:.2f}%", "Alpha": "{:+.2f}%"}),
                            width="stretch", hide_index=True, height=300,
                        )

# ------------------------------------------------------------------ view: Metrics
elif view == "Metrics":
    header(
        "🧮 Metrics",
        "Expectancy, risk and the best/worst trades for a chosen horizon and exit rule.",
    )
    n, sc = pick_rule("m")
    t = trade_table(n, sc)
    if t.empty:
        st.warning("No trades with data for this horizon yet.")
        st.stop()
    m = metrics(t["ret"])

    with st.container(border=True):
        st.markdown("**Returns**")
        r1 = st.columns(4)
        r1[0].metric("Expectancy / trade", fmt_pct(m["expectancy"], True))
        r1[1].metric("Median return", fmt_pct(m["median"], True))
        r1[2].metric("Avg gain", fmt_pct(m["avg_gain"], True))
        r1[3].metric("Avg loss", fmt_pct(m["avg_loss"], True))
    with st.container(border=True):
        st.markdown("**Quality**")
        r2 = st.columns(4)
        r2[0].metric("Win rate", fmt_pct(m["win"]))
        r2[1].metric("Profit factor", "∞" if np.isinf(m["pf"]) else f"{m['pf']:.2f}")
        r2[2].metric("Max drawdown", fmt_pct(m["max_dd"], True))
        r2[3].metric("Longest losing streak", f"{m['streak']} trades")
    with st.container(border=True):
        st.markdown("**Pain inside the window**")
        r3 = st.columns(4)
        r3[0].metric("Trades counted", m["trades"])
        r3[1].metric("Avg lowest dip", fmt_pct(t["mae"].mean(), True))
        r3[2].metric("Worst dip", fmt_pct(t["mae"].min(), True))
        r3[3].metric("Dipped below -SL", f"{(t['mae'] <= -used_sl).sum()}")

    with st.expander("ℹ️ How these are calculated"):
        st.write(
            "Expectancy = average return per trade · Profit factor = total gains ÷ total losses · "
            "Max drawdown = biggest fall of the running sum of trade returns, in order of signal "
            "date · Dip = lowest Low inside the horizon vs entry (measured without exit rules)."
        )

    cols = ["date", "symbol", "sector", "marketcap", "ret"]
    show_t = t[cols].assign(date=t["date"].dt.date).rename(columns={"ret": "return %"})
    fmt = {"return %": "{:+.2f}%"}
    a, b = st.columns(2)
    a.subheader("🏆 Best 5 trades")
    a.dataframe(
        show_t.nlargest(5, "return %").style.map(color, subset=["return %"]).format(fmt),
        width="stretch", hide_index=True,
    )
    b.subheader("💥 Worst 5 trades")
    b.dataframe(
        show_t.nsmallest(5, "return %").style.map(color, subset=["return %"]).format(fmt),
        width="stretch", hide_index=True,
    )

# ------------------------------------------------------------------ view: Portfolio
elif view == "Portfolio":
    header("💼 Portfolio", "What a real account would have felt: fixed money per trade, a limit on open positions, and costs.")
    n, sc = pick_rule("p")
    t = trade_table(n, sc)
    if t.empty:
        st.warning("No trades with data for this horizon yet.")
        st.stop()
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        capital = c1.number_input("Starting capital (Rs)", min_value=100000, max_value=100000000,
                                  value=1000000, step=100000, key="pf_cap")
        max_pos = c2.number_input("Max open positions", min_value=1, max_value=100, value=10, key="pf_k")
        cost = c3.number_input("Cost per trade (%)", min_value=0.0, max_value=3.0, value=0.3, step=0.05,
                               key="pf_cost", help="Round trip: brokerage, taxes and slippage.")
        reinvest = c4.toggle("Reinvest profits", value=False, key="pf_re",
                             help="Off = every position gets the same fixed amount.")
    paths = make_paths(t)
    r = run_portfolio(paths, float(capital), int(max_pos), float(cost), reinvest)
    if r is None:
        st.warning("No trades could be placed with these settings.")
        st.stop()

    size = capital / max_pos
    final = float(r["eq"].iloc[-1])
    total_signals = len(paths)
    st.info(
        f"Starting with **{inr(capital)}** and putting about **{inr(size)}** into each signal "
        f"(never more than **{int(max_pos)}** at once, **{cost:.2f}%** costs per trade), the account "
        f"would have grown to **{inr(final)}** (**{r['total_pct']:+.1f}%**) over {r['span']} days. "
        f"The worst fall from a peak was **{r['max_dd_pct']:.1f}%** "
        f"({r['dd_peak']:%d %b %Y} to {r['dd_trough']:%d %b %Y}). "
        f"**{len(r['taken'])}** of {total_signals} signals were taken; {r['skipped_full']} were skipped "
        f"because the portfolio was full and {r['skipped_dup']} because the stock was already held."
    )

    k = st.columns(4)
    k[0].metric("Final value", inr(final), f"{r['total_pct']:+.1f}%")
    k[1].metric("Worst drop from a peak", f"{r['max_dd_pct']:.1f}%")
    k[2].metric("Win rate (taken trades)", fmt_pct(r["win"]))
    k[3].metric("Profit factor", "∞" if np.isinf(r["pf"]) else f"{r['pf']:.2f}")
    k2 = st.columns(4)
    k2[0].metric("Capital in use (avg)", f"{r['avg_use_pct']:.0f}%")
    k2[1].metric("Most positions at once", r["max_open"])
    k2[2].metric("Sum of all trade returns", f"{t['ret'].sum():+.0f}%",
                 help="What the Charts page adds up. It ignores position limits and capital.")
    k2[3].metric("Annualised return", fmt_pct(r["cagr_pct"], True) if pd.notna(r["cagr_pct"]) else "needs 6+ months")

    with st.container(border=True):
        st.markdown("**Account value over time** (dashed line = starting capital)")
        plot_equity(r, float(capital))

    with st.expander("Capital in use and open positions"):
        ex = pd.DataFrame({"date": r["invested"].index, "Capital in use %": r["invested"].values / capital * 100,
                           "Open positions": r["count"].values})
        show(alt.Chart(ex).mark_area(color=BLUE, opacity=0.3, line={"color": BLUE}).encode(
            x=alt.X("date:T", title=None), y=alt.Y("Capital in use %:Q"),
            tooltip=[alt.Tooltip("date:T", format="%d-%b-%Y"), alt.Tooltip("Open positions:Q")]).properties(height=180))

    st.subheader("How many positions should you allow?")
    st.caption("Same trades, different position limits. More slots means smaller bets and fewer skipped signals.")
    ks = sorted({3, 5, 10, 20, 50, int(max_pos)})
    rows_k = []
    for kk in ks:
        rr = run_portfolio(paths, float(capital), kk, float(cost), reinvest)
        if rr is None:
            continue
        rows_k.append({
            "Max open positions": kk, "Trades taken": len(rr["taken"]), "Skipped (full)": rr["skipped_full"],
            "Return %": round(rr["total_pct"], 1), "Max drawdown %": round(rr["max_dd_pct"], 1),
            "Return / drawdown": round(rr["total_pct"] / abs(rr["max_dd_pct"]), 2) if rr["max_dd_pct"] < 0 else np.nan,
        })
    if rows_k:
        st.dataframe(pd.DataFrame(rows_k), width="stretch", hide_index=True)

    with st.expander("How this is calculated"):
        st.write(
            "Signals are taken in date order. Each gets capital divided by the position limit. "
            "If the portfolio is full, or you already hold that stock, the signal is skipped. "
            "A position uses the exit rule you chose above (fixed days, stop-loss or target). "
            "Value is marked to each day's close while a trade is open, so the drawdown includes "
            "the dips inside trades, not only the final results. Costs are taken when a trade closes."
        )
    with st.expander("Trades taken"):
        tk = r["taken"].assign(entry=r["taken"]["entry"].dt.date, exit=r["taken"]["exit"].dt.date)
        st.dataframe(tk.style.map(color, subset=["return_net"]).format(
            {"size": "{:,.0f}", "return_net": "{:+.2f}%", "pnl": "{:+,.0f}"}),
            width="stretch", hide_index=True, height=300)

# ------------------------------------------------------------------ view: Insights
elif view == "Insights":
    header("🔬 Insights", "What did the winning trades have in common on the day of the signal?")
    n, sc = pick_rule("i")
    t = trade_table(n, sc)
    if len(t) < 30:
        st.warning(f"Only {len(t)} trades with data for this horizon. At least 30 are needed to compare winners and losers.")
        st.stop()
    with st.expander("How to read this page"):
        st.write(
            "A winner is a trade that ended above zero. For each measurement taken on the signal day "
            "(RSI, volume, trend, market health) we compare winners with losers. "
            "**Reliability** is how strong the link is (above 2 is worth a look, above 3 is stronger). "
            "**Both halves agree** checks that the link points the same way in the first and the second half "
            "of the period. With about ten measurements, one or two will look good by pure luck, "
            "so only trust a feature that is reliable AND agrees in both halves, and then confirm it on new signals."
        )
    ft = feature_table(t)
    if ft.empty:
        st.info("Feature values are not available yet. Click **Run analysis** again so they are calculated from the price cache.")
        st.stop()

    good = ft[ft["Verdict"].isin(["✅ Promising", "🟡 Weak signal"])]
    if len(good):
        lines = []
        for rec in good.head(3).to_dict("records"):
            word = "higher" if rec["Winners median"] > rec["Losers median"] else "lower"
            lines.append(f"- Winners had **{word}** {rec['Feature'].lower()}: median {rec['Winners median']:.1f} vs {rec['Losers median']:.1f} for losers ({rec['Verdict']}).")
        st.success("Features that separated winners from losers:\n\n" + "\n".join(lines))
    else:
        st.info("No measurement separates winners from losers reliably. That is useful too: the scan itself is the edge, and extra filters would mostly fit noise.")

    st.dataframe(
        ft.drop(columns=["key"]).style.format(
            {"Winners median": "{:.2f}", "Losers median": "{:.2f}", "Correlation": "{:+.2f}", "Reliability": "{:.1f}"}),
        width="stretch", hide_index=True,
    )

    st.subheader("Look closer at one feature")
    keys = ft["key"].tolist()
    labels = {k_: FEATURES[k_][0] for k_ in keys}
    sel = st.selectbox("Feature", keys, format_func=lambda k_: labels[k_])
    st.caption(FEATURES[sel][1])
    bs = bucket_stats(t, sel)
    if bs is not None:
        order = bs["label"].tolist()
        c1, c2 = st.columns(2)
        with c1.container(border=True):
            st.markdown("**Average return in each group**")
            show(alt.Chart(bs).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                x=alt.X("label:N", sort=order, title=labels[sel], axis=alt.Axis(labelAngle=-30)),
                y=alt.Y("avg:Q", title="Avg return %"),
                color=alt.condition(alt.datum.avg >= 0, alt.value(BLUE), alt.value(RED)),
                tooltip=["label", "trades", alt.Tooltip("avg:Q", format=".2f")]))
        with c2.container(border=True):
            st.markdown("**Win rate in each group**")
            wb = alt.Chart(bs).encode(
                x=alt.X("label:N", sort=order, title=labels[sel], axis=alt.Axis(labelAngle=-30)),
                y=alt.Y("win:Q", title="Win rate %", scale=alt.Scale(domain=[0, 100])))
            half_line = alt.Chart(pd.DataFrame({"y": [50]})).mark_rule(color=GRAY, strokeDash=[4, 4]).encode(y="y:Q")
            show(wb.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, color=BLUE).encode(
                tooltip=["label", "trades", alt.Tooltip("win:Q", format=".0f")]) + half_line)
        st.caption("Trades are sorted by this value and split into equal-sized groups, lowest to highest.")

    st.subheader("Try a filter")
    xs = t[sel].dropna()
    lo_v, hi_v = float(xs.quantile(0.05)), float(xs.quantile(0.95))
    if hi_v > lo_v:
        f1, f2 = st.columns([2, 1])
        thr = f1.slider("Threshold", lo_v, hi_v, float(xs.median()), step=(hi_v - lo_v) / 100, key="ins_thr")
        keep_ge = f2.radio("Keep trades with value", ["at or above", "at or below"], key="ins_dir") == "at or above"
        has = t[sel].notna()
        mask = has & ((t[sel] >= thr) if keep_ge else (t[sel] <= thr))
        kept, dropped = t[mask], t[has & ~mask]

        def line_of(d_):
            if len(d_) == 0:
                return {"Trades": 0, "Win rate": "-", "Avg return": "-", "Profit factor": "-"}
            mm = metrics(d_["ret"])
            return {"Trades": len(d_), "Win rate": fmt_pct(mm["win"]), "Avg return": fmt_pct(mm["expectancy"], True),
                    "Profit factor": "∞" if np.isinf(mm["pf"]) else f"{mm['pf']:.2f}"}

        cmp_df = pd.DataFrame({"All trades": line_of(t[has]), "Kept by filter": line_of(kept),
                               "Dropped": line_of(dropped)}).astype(str)
        st.dataframe(cmp_df, width="stretch")

        def halves(d_):
            hh = len(d_) // 2
            return d_.iloc[:hh]["ret"].mean(), d_.iloc[hh:]["ret"].mean()

        if len(kept) < 30:
            st.warning(f"Only {len(kept)} trades pass this filter. Too few to trust.")
        else:
            a1, a2 = halves(t[has])
            k1, k2 = halves(kept)
            if k1 > a1 and k2 > a2:
                st.success(f"The filter helps in both halves (first half {a1:+.1f}% to {k1:+.1f}%, second half {a2:+.1f}% to {k2:+.1f}%) while keeping {len(kept) / max(has.sum(), 1) * 100:.0f}% of trades.")
            else:
                st.warning(f"The filter does not help in both halves (first half {a1:+.1f}% to {k1:+.1f}%, second half {a2:+.1f}% to {k2:+.1f}%). It may only fit the past.")
    else:
        st.info("This feature has almost no variation, so a filter would not do anything.")

# ------------------------------------------------------------------ view: Data checks
elif view == "Data checks":
    header("🛡️ Data checks", "Splits and bonuses can fake a crash or a rally. This page finds them.")
    with st.expander("Why this matters", expanded=True):
        st.write(
            "If a stock splits 1:5, an unadjusted price series shows a sudden 80% fall. That distorts RSI and PSAR "
            "(so a fake signal can appear) and turns a normal holding into a huge fake loss. "
            f"The guard flags any one-day move beyond +/-{guard_thr:g}% (change it in the sidebar settings). "
            "A trade is flagged if such a move sits in the 90 days before entry (indicators distorted) "
            "or the 70 days after entry (return wrong)."
        )
    sym_set = set(res_all["symbol"])
    ev_sig = _events[_events["symbol"].isin(sym_set)]
    k = st.columns(4)
    k[0].metric("Stocks in price cache", len(load_price_store()))
    k[1].metric("Big-move events (all stocks)", len(_events))
    k[2].metric("Trades flagged", n_flagged, f"{n_flagged / max(len(res_all), 1) * 100:.1f}% of signals", delta_color="off")
    k[3].metric("Trades excluded now", n_flagged if drop_flagged else 0)

    t1, t2 = st.tabs(["Flagged trades", "Events in your signal stocks"])
    with t1:
        fl = res_all[res_all["guard_flag"] != ""]
        if fl.empty:
            st.success("No trade is affected by a split-like jump.")
        else:
            show_fl = fl[["date", "symbol", "guard_flag", "guard_event"]].rename(
                columns={"guard_flag": "Problem", "guard_event": "Jump on"})
            show_fl["Jump on"] = pd.to_datetime(show_fl["Jump on"]).dt.date
            st.dataframe(show_fl, width="stretch", hide_index=True, height=320)
    with t2:
        if ev_sig.empty:
            st.info("None of the signal stocks has a big one-day move in the cached data.")
        else:
            e2 = ev_sig.assign(date=ev_sig["date"].dt.date).sort_values("date", ascending=False)
            st.dataframe(
                e2.rename(columns={"prev_close": "Previous close", "close": "Close", "move_pct": "Move %",
                                   "ratio": "Price ratio", "kind": "What it looks like"}).style.format(
                    {"Previous close": "{:.2f}", "Close": "{:.2f}", "Move %": "{:+.1f}", "Price ratio": "{:.2f}"}),
                width="stretch", hide_index=True, height=320)
            st.caption("Price ratio = previous close divided by close. A ratio near 2, 5 or 10 points to a 1:2, 1:5 or 1:10 split.")

            labels_e = [f"{r_.symbol} · {r_.date:%d-%b-%Y} · {r_.move_pct:+.0f}%" for r_ in ev_sig.itertuples()]
            pick_e = st.selectbox("See one event", labels_e)
            ev_row = ev_sig.iloc[labels_e.index(pick_e)]
            h_ = get_hist(ev_row["symbol"])
            if h_ is not None:
                seg = h_["Close"].loc[ev_row["date"] - pd.Timedelta(days=60): ev_row["date"] + pd.Timedelta(days=60)]
                cdf = pd.DataFrame({"date": seg.index, "Close": seg.values})
                base = alt.Chart(cdf).encode(x=alt.X("date:T", title=None), y=alt.Y("Close:Q", scale=alt.Scale(zero=False), title="Close (Rs)"))
                vl = alt.Chart(pd.DataFrame({"d": [ev_row["date"]]})).mark_rule(color=RED, strokeDash=[5, 4]).encode(x="d:T")
                with st.container(border=True):
                    show(base.mark_line(color=BLUE, strokeWidth=2) + vl)

# ------------------------------------------------------------------ view: Charts
else:
    header(
        "📉 Charts",
        "Distribution, growth, sectors, single-stock candles, robustness and SL × Target grid.",
    )
    n, sc = pick_rule("c")
    t = trade_table(n, sc)
    if t.empty:
        st.warning("No trades with data for this horizon yet.")
        st.stop()
    t["win"] = np.where(t["ret"] >= 0, "Gain", "Loss")
    colour = alt.Scale(domain=["Gain", "Loss"], range=[BLUE, RED])

    tab_dist, tab_sec, tab_stock, tab_rob, tab_grid = st.tabs(
        ["📊 Distribution & growth", "🗺️ Sectors & time", "🕯️ Stock view",
         "🛡️ Robustness", "🎯 SL × Target"]
    )

    with tab_dist:
        c1, c2 = st.columns(2)
        with c1.container(border=True):
            step = st.slider("Bucket size (%)", 2, 10, 5)
            hist = (
                t.assign(bucket=(t["ret"] // step) * step)
                .groupby(["bucket", "win"]).size().reset_index(name="trades")
            )
            st.markdown("**Return distribution**")
            show(
                alt.Chart(hist).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                    x=alt.X("bucket:Q", title="Return bucket (%)", bin=alt.Bin(step=step)),
                    y=alt.Y("trades:Q", title="Trades"),
                    color=alt.Color("win:N", scale=colour, legend=None),
                    tooltip=["bucket", "trades"],
                )
            )

        with c2.container(border=True):
            cum = t["ret"].cumsum().reset_index(drop=True)
            cdf = pd.DataFrame({"trade": range(1, len(cum) + 1), "cum": cum})
            trough_i = int((cum.cummax() - cum).idxmax())
            peak_val = cum.cummax().iloc[trough_i]
            peak_pos = int(cum.iloc[: trough_i + 1].idxmax())
            st.markdown("**Cumulative return** (sum of trade returns, by signal date)")
            line = alt.Chart(cdf).mark_line(color=BLUE, strokeWidth=2).encode(
                x=alt.X("trade:Q", title="Trade #"),
                y=alt.Y("cum:Q", title="Cumulative %"),
                tooltip=["trade", alt.Tooltip("cum:Q", format=".1f")],
            )
            dd = alt.Chart(
                pd.DataFrame({"a": [peak_pos + 1], "b": [trough_i + 1]})
            ).mark_rect(color=RED, opacity=0.15).encode(x="a:Q", x2="b:Q")
            show(dd + line)
            st.caption(f"Red band = max drawdown ({cum.iloc[trough_i] - peak_val:.1f} points).")

    with tab_sec:
        c3, c4 = st.columns(2)
        rows = []
        for h in HORIZONS:
            ec = f"ret_{h}%" if sc is None else f"x_end_{sc}_{h}%"
            if ec in res.columns:
                g = res.groupby("sector")[ec].mean().reset_index()
                g.columns = ["sector", "avg"]
                g["horizon"] = str(h)
                rows.append(g)
        with c3.container(border=True):
            st.markdown("**Average return, sector × horizon**")
            if rows:
                hm = pd.concat(rows)
                base = alt.Chart(hm).encode(
                    x=alt.X("horizon:O", title="Days", sort=[str(h) for h in HORIZONS]),
                    y=alt.Y("sector:N", title=None),
                )
                show(
                    base.mark_rect().encode(
                        color=alt.Color(
                            "avg:Q", scale=alt.Scale(scheme="redblue", domainMid=0), legend=None
                        )
                    )
                    + base.mark_text(fontSize=11).encode(text=alt.Text("avg:Q", format=".1f"))
                )
            if res["sector"].nunique() <= 1:
                st.caption("Signals from page 2 have no sector. Upload a CSV with a Sector "
                           "column to see this split.")

        with c4.container(border=True):
            mon = (
                t.assign(month=t["date"].dt.to_period("M").dt.to_timestamp())
                .groupby("month")["ret"].mean().reset_index()
            )
            mon["win"] = np.where(mon["ret"] >= 0, "Gain", "Loss")
            st.markdown("**Average return by signal month**")
            show(
                alt.Chart(mon).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                    x=alt.X("month:T", title=None, timeUnit="yearmonth"),
                    y=alt.Y("ret:Q", title="Avg return %"),
                    color=alt.Color("win:N", scale=colour, legend=None),
                    tooltip=[alt.Tooltip("month:T", format="%b %Y"),
                             alt.Tooltip("ret:Q", format=".1f")],
                )
            )

    with tab_stock:
        labels = [f"{r.symbol} · {r.date:%d-%b-%Y} · {r.ret:+.1f}%" for r in t.itertuples()]
        pick = st.selectbox("Trade", labels)
        r = t.iloc[labels.index(pick)]
        df = get_ohlc(r["symbol"], (r["date"] - pd.Timedelta(days=5)).strftime("%Y-%m-%d"))
        if df is None:
            st.warning("No price data for this stock.")
        else:
            lo = pd.Timestamp(r["entry_date"]) - pd.Timedelta(days=25)
            hi = pd.Timestamp(r["end"]) + pd.Timedelta(days=7)
            cd = df[(df.index >= lo) & (df.index <= hi)].reset_index()
            cd = cd.rename(columns={cd.columns[0]: "Date"})
            entry = float(r["entry_price"])
            k = st.columns(4)
            k[0].metric("Entry", f"{entry:.2f}")
            k[1].metric("Return", f"{r['ret']:+.2f}%")
            k[2].metric("Lowest dip", fmt_pct(r["mae"], True))
            k[3].metric("Sector", r["sector"])
            ysc = alt.Scale(zero=False)
            b = alt.Chart(cd).encode(
                x=alt.X("Date:T", title=None),
                color=alt.condition(
                    "datum.Close >= datum.Open", alt.value(BLUE), alt.value(RED)
                ),
            )
            wick = b.mark_rule().encode(y=alt.Y("Low:Q", scale=ysc, title="Price"), y2="High:Q")
            body = b.mark_bar(size=7).encode(y=alt.Y("Open:Q", scale=ysc), y2="Close:Q")
            lv = pd.DataFrame(
                {
                    "label": ["Entry", f"Stop-loss {used_sl:g}%", f"Target {used_tg:g}%"],
                    "price": [entry, entry * (1 - used_sl / 100), entry * (1 + used_tg / 100)],
                }
            )
            levels = alt.Chart(lv).mark_rule(strokeDash=[5, 4]).encode(
                y=alt.Y("price:Q", scale=ysc),
                color=alt.Color(
                    "label:N", title=None,
                    scale=alt.Scale(domain=lv["label"].tolist(), range=[GRAY, RED, GREEN]),
                ),
            )
            vline = alt.Chart(pd.DataFrame({"d": [pd.Timestamp(r["entry_date"])]})).mark_rule(
                color=GRAY, opacity=0.4
            ).encode(x="d:T")
            with st.container(border=True):
                show(wick + body + levels + vline)

    with tab_rob:
        st.markdown("**Does it hold up? First half vs second half**")
        half = len(t) // 2
        parts = {
            "First half": t.iloc[:half]["ret"],
            "Second half": t.iloc[half:]["ret"],
            "All": t["ret"],
        }
        rob = {}
        for k_, v in parts.items():
            mm = metrics(v)
            rob[k_] = {
                "Trades": mm["trades"],
                "Win rate": fmt_pct(mm["win"]),
                "Expectancy": fmt_pct(mm["expectancy"], True),
                "Profit factor": "∞" if np.isinf(mm["pf"]) else f"{mm['pf']:.2f}",
                "Avg gain": fmt_pct(mm["avg_gain"], True),
                "Avg loss": fmt_pct(mm["avg_loss"], True),
            }
        st.dataframe(pd.DataFrame(rob).astype(str), width="stretch")
        st.caption(
            "If the second half looks much worse than the first, the strategy may have been "
            "fitted to one market phase."
        )

    with tab_grid:
        st.markdown("**Stop-loss × Target grid**")
        st.caption(
            f"Re-runs every trade for the selected {n}-day horizon with each SL/Target pair "
            "(both rules on). Gap-down opens exit at the open."
        )
        SLS, TGS = [2, 3, 5, 7, 10], [5, 10, 15, 20, 30]
        if st.button("▶ Run grid"):
            wins = []
            bar = st.progress(0.0, text="Preparing trades...")
            recs = res.to_dict("records")
            for k_, rec in enumerate(recs):
                if pd.isna(rec.get("entry_date")):
                    continue
                dfx = get_ohlc(
                    rec["symbol"],
                    (pd.Timestamp(rec["date"]) - pd.Timedelta(days=5)).strftime("%Y-%m-%d"),
                )
                if dfx is None:
                    continue
                ed = pd.Timestamp(rec["entry_date"])
                ei = dfx.index.get_loc(ed)
                w = get_window(dfx, ei, ed, n, used_mode)
                if w is not None:
                    wins.append((w, float(dfx["Close"].iloc[ei])))
                if k_ % 25 == 0 or k_ == len(recs) - 1:
                    bar.progress((k_ + 1) / len(recs))
            bar.empty()
            g = []
            for sl_v in SLS:
                for tg_v in TGS:
                    rr = pd.Series([simulate(w, e, sl_v, tg_v, True, True)[0] for w, e in wins])
                    mm = metrics(rr)
                    g.append(
                        {"SL %": sl_v, "Target %": tg_v, "Expectancy": mm["expectancy"],
                         "Win rate": mm["win"], "Trades": mm["trades"]}
                    )
            st.session_state["t3_grid"] = (n, pd.DataFrame(g))
        if "t3_grid" in st.session_state:
            gn, gdf = st.session_state["t3_grid"]
            st.write(f"Results for {gn}-day horizon")
            g_tabs = st.tabs(["Expectancy %", "Win rate %"])
            for tab, col, fmt_s in zip(g_tabs, ["Expectancy", "Win rate"], [".1f", ".0f"]):
                base = alt.Chart(gdf).encode(
                    x=alt.X("Target %:O"), y=alt.Y("SL %:O", sort="descending")
                )
                show(
                    base.mark_rect().encode(
                        color=alt.Color(
                            f"{col}:Q", legend=None,
                            scale=alt.Scale(
                                scheme="redblue", domainMid=0 if col == "Expectancy" else 50
                            ),
                        )
                    )
                    + base.mark_text(fontSize=12).encode(text=alt.Text(f"{col}:Q", format=fmt_s)),
                    tab,
                )
