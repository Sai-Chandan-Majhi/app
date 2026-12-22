import datetime as dt
import itertools
import pickle
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st
from pygrowwapi.client import GrowwClient

import chartink_engine as ce
from chartink_tools import clause_for, empty_strats, named_rows

st.set_page_config(page_title="Historical Signals", layout="wide")
st.title("🕰️ Historical Signals")

UA = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
    "Referer": "https://www.nseindia.com/",
    "Accept": "text/csv,*/*",
}
NSE_URLS = [
    "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
    "https://archives.nseindia.com/content/equities/EQUITY_L.csv",
]
LOCAL_LIST = Path("EQUITY_L.csv")
CACHE_FILE = Path("groww_price_cache.pkl")
WEEK_MODE = "full week"  # set from the UI below
HIST_PERIOD = "2year"    # set from the UI below

CHARTINK_CLAUSE = (
    "( {cash} ( ( {cash} ( daily close >= ( weekly high - weekly low ) * 0.09 + weekly low "
    "and daily close < ( weekly high - weekly low ) * 0.146 + weekly low "
    "and daily rsi( 14 ) > 52 and 1 day ago rsi( 14 ) <= 52 "
    "and daily close > daily parabolic sar( 0.02 , 0.02 , 0.25 ) ) ) "
    "and ( {cash} ( daily close > 0 and daily volume > 0 ) ) "
    "and ( {166311} not( daily close > 0 ) ) "
    "and ( {167068} not( daily close > 0 ) ) "
    "and ( {45603} not( daily close > 0 ) ) ) )"
)


def split_symbols(text):
    seen = set()
    out = []
    for s in re.split(r"[\s,;]+", text.upper()):
        s = s.strip().removesuffix(".NS")
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


# ---------------- Universe ----------------
def _parse_equity_csv(text_or_file):
    df = pd.read_csv(text_or_file)
    df.columns = [c.strip().upper() for c in df.columns]
    sym_col = next(c for c in df.columns if c in ("SYMBOL", "TICKER", "NSECODE"))
    name_col = "NAME OF COMPANY" if "NAME OF COMPANY" in df.columns else sym_col
    out = pd.DataFrame(
        {
            "Name": df[name_col].astype(str).str.strip(),
            "Symbol": df[sym_col].astype(str).str.strip().str.upper(),
        }
    )
    return out.drop_duplicates("Symbol").reset_index(drop=True)


@st.cache_data(ttl=86400, show_spinner=False)
def load_nse_all():
    if LOCAL_LIST.exists():
        return _parse_equity_csv(LOCAL_LIST)
    last_err = None
    for url in NSE_URLS:
        try:
            r = requests.get(url, headers=UA, timeout=25)
            r.raise_for_status()
            return _parse_equity_csv(StringIO(r.text))
        except Exception as e:
            last_err = e
    raise RuntimeError(last_err)


# ---------------- Indicators ----------------
def rsi_wilder(close, n=14):
    """Wilder RSI seeded with a simple average (vectorised, no Python loop)."""
    delta = close.diff()
    gain = delta.clip(lower=0).to_numpy()
    loss = (-delta.clip(upper=0)).to_numpy()
    size = len(close)
    ag = np.full(size, np.nan)
    al = np.full(size, np.nan)
    if size > n:
        # ewm(alpha=1/n, adjust=False) is exactly Wilder's smoothing once the
        # first value is replaced by the simple-average seed
        xg = gain[n:].copy()
        xl = loss[n:].copy()
        xg[0] = gain[1:n + 1].mean()
        xl[0] = loss[1:n + 1].mean()
        ag[n:] = pd.Series(xg).ewm(alpha=1.0 / n, adjust=False).mean().to_numpy()
        al[n:] = pd.Series(xl).ewm(alpha=1.0 / n, adjust=False).mean().to_numpy()
    rs = np.divide(ag, al, out=np.full(size, np.nan), where=al != 0)
    out = 100.0 - 100.0 / (1.0 + rs)
    out[(al == 0) & (ag > 0)] = 100.0
    return pd.Series(out, index=close.index)


def rsi_ewm(close, n=14):
    """Wilder RSI via exponential smoothing (no SMA seed)."""
    d = close.diff()
    ag = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    al = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + ag / al)


def psar_mode(high, low, close, always_bull=False,
              af_start=0.02, af_step=0.02, af_max=0.25):
    h = high.values
    l = low.values
    c = close.values
    n = len(h)
    sar = np.zeros(n)
    if always_bull:
        bull = True
    else:
        bull = bool(c[1] >= c[0]) if n > 1 else True
    af = af_start
    ep = h[0] if bull else l[0]
    sar[0] = l[0] if bull else h[0]
    for i in range(1, n):
        s = sar[i - 1] + af * (ep - sar[i - 1])
        if bull:
            s = min(s, l[i - 1], l[i - 2] if i > 1 else l[i - 1])
            if l[i] < s:
                bull = False
                s = ep
                ep = l[i]
                af = af_start
            elif h[i] > ep:
                ep = h[i]
                af = min(af + af_step, af_max)
        else:
            s = max(s, h[i - 1], h[i - 2] if i > 1 else h[i - 1])
            if h[i] > s:
                bull = True
                s = ep
                ep = h[i]
                af = af_start
            elif l[i] < ep:
                ep = l[i]
                af = min(af + af_step, af_max)
        sar[i] = s
    return pd.Series(sar, index=high.index)


def psar(high, low, close):
    return psar_mode(high, low, close, always_bull=False)


def scan_parts(d):
    wk = d.index.to_period("W")
    if WEEK_MODE == "full week":
        wh = d.groupby(wk)["High"].transform("max")
        wl = d.groupby(wk)["Low"].transform("min")
    else:
        wh = d.groupby(wk)["High"].cummax()
        wl = d.groupby(wk)["Low"].cummin()
    r = rsi_wilder(d["Close"], 14)
    p = psar(d["High"], d["Low"], d["Close"])
    lower = (wh - wl) * 0.09 + wl
    upper = (wh - wl) * 0.146 + wl
    band_ok = (d["Close"] >= lower) & (d["Close"] < upper)
    rsi_x = (r > 52) & (r.shift(1) <= 52)
    psar_ok = d["Close"] > p
    out = pd.DataFrame(
        {
            "Close": d["Close"],
            "WkHigh": wh,
            "WkLow": wl,
            "Band %": (d["Close"] - wl) / (wh - wl) * 100,
            "RSI": r,
            "PrevRSI": r.shift(1),
            "PSAR": p,
            "BandOK": band_ok,
            "RSIcross": rsi_x,
            "PSARok": psar_ok,
        }
    )
    out["Signal"] = band_ok & rsi_x & psar_ok & (d["Volume"] > 0)
    return out


def _week_codes(index):
    # Monday-to-Sunday week number for every date (dates must be sorted)
    days = index.values.astype("datetime64[D]").astype("int64")
    return (days + 3) // 7


def scan_signal(d):
    # Same result as scan_parts(d)["Signal"], but built from plain arrays, and the
    # slow PSAR loop only runs for stocks that already pass the other conditions.
    c = d["Close"].to_numpy()
    h = d["High"].to_numpy()
    l = d["Low"].to_numpy()
    v = d["Volume"].to_numpy()
    wc = _week_codes(d.index)
    if WEEK_MODE == "full week":
        starts = np.flatnonzero(np.r_[True, wc[1:] != wc[:-1]])
        counts = np.diff(np.r_[starts, len(c)])
        wh = np.repeat(np.maximum.reduceat(h, starts), counts)
        wl = np.repeat(np.minimum.reduceat(l, starts), counts)
    else:
        wh = pd.Series(h).groupby(wc).cummax().to_numpy()
        wl = pd.Series(l).groupby(wc).cummin().to_numpy()
    lower = (wh - wl) * 0.09 + wl
    upper = (wh - wl) * 0.146 + wl
    band = (c >= lower) & (c < upper)
    r = rsi_wilder(d["Close"], 14).to_numpy()
    prev = np.r_[np.nan, r[:-1]]
    with np.errstate(invalid="ignore"):
        cross = (r > 52) & (prev <= 52)
    cand = band & cross & (v > 0)
    if cand.any():
        sar = psar(d["High"], d["Low"], d["Close"]).to_numpy()
        cand = cand & (c > sar)
    return pd.Series(cand, index=d.index)


# ---------------- Calibration helpers ----------------
W_NAMES = ["week-to-date", "full week", "previous week"]
R_NAMES = ["RSI Wilder-SMA seed", "RSI EWM"]
P_NAMES = ["PSAR start by trend", "PSAR start up"]


def weekly_ranges(d):
    wk = d.index.to_period("W")
    wtd = (d.groupby(wk)["High"].cummax(), d.groupby(wk)["Low"].cummin())
    full = (
        d.groupby(wk)["High"].transform("max"),
        d.groupby(wk)["Low"].transform("min"),
    )
    wmax = d["High"].groupby(wk).max()
    wmin = d["Low"].groupby(wk).min()
    prev = (
        pd.Series(wmax.shift(1).reindex(wk).values, index=d.index),
        pd.Series(wmin.shift(1).reindex(wk).values, index=d.index),
    )
    return {W_NAMES[0]: wtd, W_NAMES[1]: full, W_NAMES[2]: prev}


def variant_signals(d):
    c = d["Close"]
    vol_ok = d["Volume"] > 0
    rs = {R_NAMES[0]: rsi_wilder(c), R_NAMES[1]: rsi_ewm(c)}
    base = {}
    any_cand = False
    for wname, (wh, wl) in weekly_ranges(d).items():
        lower = (wh - wl) * 0.09 + wl
        upper = (wh - wl) * 0.146 + wl
        band = (c >= lower) & (c < upper)
        for rname, r in rs.items():
            cross = (r > 52) & (r.shift(1) <= 52)
            cand = band & cross & vol_ok
            base[(wname, rname)] = cand
            if bool(cand.any()):
                any_cand = True
    ps = None
    if any_cand:  # the slow part, only when some variant can still match
        ps = {
            P_NAMES[0]: psar_mode(d["High"], d["Low"], c, False),
            P_NAMES[1]: psar_mode(d["High"], d["Low"], c, True),
        }
    none = pd.Series(False, index=d.index)
    out = {}
    for (wname, rname), cand in base.items():
        for pname in P_NAMES:
            if ps is None:
                out[(wname, rname, pname)] = none
            else:
                out[(wname, rname, pname)] = (cand & (c > ps[pname])).fillna(False)
    return out


# ---------------- Price data from Groww (daily disk cache) ----------------
_tls = threading.local()


def _client():
    if not hasattr(_tls, "c"):
        _tls.c = GrowwClient()
    return _tls.c


def fetch_history(sym):
    for attempt in range(3):
        try:
            candles = _client().history_price(sym, HIST_PERIOD, "1day")
            if not candles:
                return sym, None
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
            d = d.dropna(subset=["Close"])
            if len(d) >= 20:
                return sym, d
            return sym, None
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return sym, None


def load_history(symbols, retry_failed=False, workers=4):
    cache_file = Path(f"groww_price_cache_{HIST_PERIOD}.pkl")
    today = dt.date.today().isoformat()
    cache = {"date": today, "data": {}, "failed": set()}
    if cache_file.exists():
        try:
            with open(cache_file, "rb") as f:
                c = pickle.load(f)
            if c.get("date") == today:
                cache = c
        except Exception:
            pass
    if retry_failed:
        cache["failed"] = set()

    todo = [
        s for s in symbols
        if s not in cache["data"] and s not in cache["failed"]
    ]
    if todo:
        bar = st.progress(0.0, text=f"Downloading 0/{len(todo)}")
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(fetch_history, s) for s in todo]
            for i, fut in enumerate(as_completed(futs), 1):
                s, d = fut.result()
                if d is None:
                    cache["failed"].add(s)
                else:
                    cache["data"][s] = d
                if i % 20 == 0 or i == len(todo):
                    bar.progress(i / len(todo), text=f"Downloading {i}/{len(todo)}")
                if i % 300 == 0:
                    with open(cache_file, "wb") as f:
                        pickle.dump(cache, f)
        bar.empty()
        with open(cache_file, "wb") as f:
            pickle.dump(cache, f)

    ok = {s: cache["data"][s] for s in symbols if s in cache["data"]}
    return ok, len(symbols) - len(ok)


def trim_today(d, include_today):
    if not include_today and len(d) and d.index[-1].date() == dt.date.today():
        return d.iloc[:-1]
    return d


# ---------------- History start / warm-up helpers ----------------
def history_start(hist):
    # typical first date of the downloaded history
    firsts = [d.index[0] for d in hist.values() if len(d)]
    return pd.Series(firsts).median() if firsts else pd.NaT


def valid_from(d, cutoff, hist_start, warm_bars):
    # Stocks whose history was cut off by the download window need a warm-up for
    # RSI and PSAR. Stocks listed later start fresh, like they do on Chartink.
    if warm_bars > 0 and hist_start is not None and not pd.isna(hist_start):
        if d.index[0] <= hist_start + pd.Timedelta(days=7):
            k = min(int(warm_bars), len(d) - 1)
            return max(cutoff, d.index[k])
    return cutoff


@st.cache_resource(show_spinner=False)
def resolve_period(requested):
    # '10year' is experimental: test it once with one stock, fall back to 5year if needed.
    if requested != "10year":
        return requested, None
    try:
        c = GrowwClient().history_price("RELIANCE", "10year", "1day")
        if c and len(c) > 1400:  # ~5 years is about 1,235 bars
            return "10year", None
        return "5year", "Groww returned only about 5 years for '10year', so 5year is used."
    except Exception as e:
        return "5year", f"Groww did not accept '10year' ({e}). Using 5year instead."


# ---------------- Chartink backtest (experimental) ----------------
def fetch_chartink_backtest():
    s = requests.Session()
    s.headers.update({"User-Agent": "Mozilla/5.0"})
    resp = s.get("https://chartink.com/backtest", timeout=20)
    html = resp.text
    m = (
        re.search(r'name="csrf-token"\s+content="([^"]+)"', html)
        or re.search(r'content="([^"]+)"\s+name="csrf-token"', html)
    )
    if not m:
        raise RuntimeError(
            f"No CSRF token found (HTTP {resp.status_code}, final URL {resp.url}). "
            "Chartink probably requires login for backtests or blocked the request."
        )
    token = m.group(1)
    r = s.post(
        "https://chartink.com/backtest/process",
        data={"scan_clause": CHARTINK_CLAUSE},
        headers={
            "X-CSRF-TOKEN": token,
            "X-Requested-With": "XMLHttpRequest",
            "Referer": "https://chartink.com/backtest",
        },
        timeout=60,
    )
    r.raise_for_status()
    res = r.json()
    meta = res.get("metaData", [{}])
    if isinstance(meta, list):
        meta = meta[0] if meta else {}
    if not isinstance(meta, dict):
        meta = {}
    times = meta.get("tradeTimes", [])
    lists = res.get("aggregatedStockList", [])
    rows = []
    for ts, stocks in zip(times, lists):
        unit = "ms" if ts > 1e11 else "s"
        date = pd.to_datetime(ts, unit=unit).date()
        if stocks and isinstance(stocks[0], dict):
            syms = [x.get("nsecode") or x.get("symbol") for x in stocks]
        else:
            syms = stocks[0::3]
        for x in syms:
            if x:
                rows.append({"Date": date, "Symbol": x})
    return pd.DataFrame(rows, columns=["Date", "Symbol"]), list(res.keys())


def show_live_check(choice, last_hit, last_day, have):
    """Compare what Chartink returned live (page 1) with what this engine flags on the latest day."""
    results = (st.session_state.get("multi") or ({}, {}))[0]
    if choice not in results:
        with st.expander("🔎 Check this strategy against Chartink's live result"):
            st.caption("Run this strategy on the Live Scanner page first (🚀 Run all). This check then compares "
                       "the stocks Chartink returned with the stocks this engine flags on the latest day, "
                       "which shows whether the engine reads your strategy the way Chartink does.")
        return
    live_df = results[choice][0]
    live = set(live_df["Symbol"]) if len(live_df) else set()
    engine = {x for x, v in last_hit.items() if v}
    known = live & have                       # Chartink stocks we also have prices for
    both = known & engine
    only_engine = sorted(engine - live)
    only_live = sorted(known - engine)
    no_prices = live - have
    union = len(known | engine)
    agree = 100.0 if union == 0 else len(both) / union * 100
    day = max(last_day.values()) if last_day else None
    with st.expander(f"🔎 Check against Chartink's live result: {agree:.0f}% agree", expanded=agree < 90):
        k = st.columns(4)
        k[0].metric("Chartink returned", len(live))
        k[1].metric("Engine flags (latest day)", len(engine))
        k[2].metric("In both", len(both))
        k[3].metric("Agreement", f"{agree:.0f}%")
        st.caption(
            f"The engine's answer is for the latest price day in the data ({day:%d %b %Y}). For a fair comparison "
            "the Chartink run on page 1 and the prices must be from the same day, so run both after the market closes. "
            + (f"{len(no_prices)} Chartink stock(s) have no price data here and are left out." if no_prices else "")
        )
        c1, c2 = st.columns(2)
        c1.markdown(f"**Only the engine flags ({len(only_engine)})**")
        c1.dataframe(pd.DataFrame({"Symbol": only_engine}), hide_index=True, height=200)
        c2.markdown(f"**Only Chartink returns ({len(only_live)})**")
        c2.dataframe(pd.DataFrame({"Symbol": only_live}), hide_index=True, height=200)
        if agree >= 95:
            st.success("The engine reads this strategy the way Chartink does.")
        elif agree >= 80:
            st.warning("Close, but not identical. Small differences can come from price data or from how an indicator "
                       "is smoothed. Look at the stocks in the two lists.")
        else:
            st.error("Large difference. Treat this back-test with caution and tell me which indicators the strategy uses.")


# ---------------- Which strategy? Only the ones YOU added on the Live Scanner page ----------------
CLAUSES = st.session_state.setdefault("clauses", {})
strat_by_name = {r["name"]: r for r in named_rows(st.session_state.get("strats", empty_strats()))}
if not strat_by_name:
    st.info("You have not added a strategy yet. Add one on the Live Scanner page (page 1), "
            "then open this page again. Your strategies stay in this browser session and are not shared.")
    st.page_link("lipun.py", label="Go to the Live Scanner", icon="📈")
    st.stop()
strat_options = list(strat_by_name)
if "bt_strategy" in st.session_state:  # hand-off from the Live Scanner page
    handed = st.session_state.pop("bt_strategy")
    if handed in strat_options:
        st.session_state["bt_choice"] = handed
if st.session_state.get("bt_choice") not in strat_options:
    st.session_state["bt_choice"] = strat_options[0]
choice = st.selectbox(
    "Strategy to back-test", strat_options, key="bt_choice",
    help="These are the strategies you added on the Live Scanner page, nothing else. "
    "Pick one to see which stocks satisfied it over the past months.",
)
use_engine = True
compiled = None
can_run = True
CUSTOMS = st.session_state.setdefault("customs", {})
if use_engine:
    clause, note = clause_for(CLAUSES, strat_by_name[choice]["value"], allow_fetch=True)
    if clause is None:
        st.error(note)
        can_run = False
    else:
        ok_p, msg_p, ignored_c = ce.check_clause(clause, CUSTOMS, allow_missing=True)  # can it be read at all?
        refs = ce.custom_refs(ce.compile_clause(clause)) if ok_p else []
        if refs:
            st.info("This strategy uses Chartink custom function(s), the ones marked with ⚡ on Chartink. "
                    "Their formulas are not in the scan clause, so enter each one below.")
            for cid, params in refs:
                key = f"custom_{cid}"
                st.session_state.setdefault(key, CUSTOMS.get(cid, ""))
                st.text_area(
                    f"Formula for Chartink function {cid}  ({params})", key=key, height=80,
                    placeholder="for example:  abs( close - open ) / ( high - low ) * 100",
                    help="Write it with Chartink words: close, open, high, low, volume, abs( ), and + - * /. "
                    "You can see a function's formula on Chartink by opening it from the scan.",
                )
                CUSTOMS[cid] = st.session_state[key]
            with st.expander("Not sure which formula? Two common meanings of 'candle body percent'"):
                st.markdown(
                    "- **of the day's range:** `abs( close - open ) / ( high - low ) * 100`\n"
                    "- **of the open:** `abs( close - open ) / open * 100`\n\n"
                    "Try one, run the scan, then open **Check against Chartink's live result** below. "
                    "If the agreement is high, your formula matches Chartink's."
                )
        ok_c, msg_c, _ = ce.check_clause(clause, CUSTOMS)
        if ok_c:
            compiled = ce.compile_clause(clause)
            st.success("✅ This strategy can be back-tested.")
            if ignored_c:
                st.caption("Ignored (stock lists we do not have, exclusions only): "
                           + ", ".join("{" + g + "}" for g in ignored_c))
        else:
            st.error(f"⚠️ This strategy cannot be back-tested yet: {msg_c}")
            if not refs:
                st.caption(ce.supported_text())
            can_run = False
        with st.expander("Scan clause"):
            st.code(clause, language="text")

# ---------------- UI: controls ----------------
c1, c2, c3, c4 = st.columns(4)
months = c1.number_input("Months back", 1, 60, 9)
include_today = c2.checkbox(
    "Include today's candle", value=True,
    help="During market hours today's candle is incomplete.",
)
compare_ci = False  # that comparison only exists for the old built-in scan
retry_failed = c4.checkbox("Retry failed downloads", value=False)

d1, d2 = st.columns(2)
limit_n = d1.number_input("Test mode: only first N symbols (0 = all)", 0, 5000, 0)
workers = d2.slider(
    "Parallel downloads", 1, 8, 4,
    help="Lower this if Groww starts rejecting requests.",
)

if use_engine:
    WEEK_MODE = "full week"
    st.caption("Weekly values use the whole calendar week, which matched Chartink's own historical results.")
else:
    WEEK_MODE = st.selectbox(
        "Weekly high/low definition",
        ["full week", "week-to-date"],
        index=0,
        help="'full week' matched Chartink's historical results in calibration "
        "(93% recall). It uses the whole week's range, including days after the "
        "signal day, so it cannot be traded in real time. 'week-to-date' is what "
        "you would actually see on that day.",
    )

period_choice = st.selectbox(
    "Price history to download",
    ["2year", "5year", "10year"],
    index=0,
    help="Longer history lets you scan further back. The first part of any download "
    "is only warm-up for RSI and PSAR (see the setting below). '10year' is experimental: "
    "if Groww does not support it the app falls back to 5year, and it needs a lot of "
    "memory. Each choice has its own daily cache, so the first run after switching "
    "downloads everything again.",
)
HIST_PERIOD, _period_note = resolve_period(period_choice)
if _period_note:
    st.info(_period_note)

f1, f2 = st.columns(2)
use_from = f1.checkbox(
    "Use a start date instead of 'Months back'", value=False,
    help="Handy to match the exact window of your Chartink list.",
)
from_date = f2.date_input(
    "Start date", value=dt.date.today() - dt.timedelta(days=240),
    disabled=not use_from,
)

w1, _w2 = st.columns(2)
warm_bars = w1.number_input(
    "Warm-up bars to skip", min_value=0, max_value=400, value=100, step=10,
    help="RSI and PSAR need about this many daily bars to settle. Signals inside this stretch "
    "at the very start of the downloaded history are skipped, only for stocks whose history "
    "was cut off by the download window. Newer listings are not affected. Set 0 to keep everything.",
)

try:
    uni = load_nse_all()
except Exception as e:
    st.error(
        f"Could not download the NSE stock list ({e}).\n\n"
        "Download EQUITY_L.csv from NSE (Market Data > Securities available "
        "for trading) and either save it next to this app as EQUITY_L.csv, "
        "or upload it below."
    )
    up = st.file_uploader("Upload EQUITY_L.csv", type=["csv"])
    if up is None:
        st.stop()
    uni = _parse_equity_csv(up)

with st.expander("➕ Add extra symbols (ETFs, anything missing from the NSE list)"):
    extra_txt = st.text_area(
        "Symbols separated by space, comma or new line", "ENIFTY SECLEDBETA"
    )
    existing = set(uni["Symbol"])
    extras = [s for s in split_symbols(extra_txt) if s not in existing]
    if extras:
        extra_df = pd.DataFrame({"Name": extras, "Symbol": extras})
        uni = pd.concat([uni, extra_df], ignore_index=True)

full_uni_syms = set(uni["Symbol"])
if limit_n:
    uni = uni.head(int(limit_n))

st.caption(
    f"Scan: **{choice}** ({WEEK_MODE}) | Data: Groww | "
    f"Universe: {len(uni)} NSE symbols (all series)"
)
run = st.button("▶️ Run historical scan", type="primary", disabled=not can_run)

if use_from:
    cutoff = pd.Timestamp(from_date)
else:
    cutoff = pd.Timestamp(dt.date.today()) - pd.DateOffset(months=months)
names = dict(zip(uni["Symbol"], uni["Name"]))

# ---------------- Run scan ----------------
if run:
    hist, failed = load_history(tuple(uni["Symbol"]), retry_failed, workers)
    st.caption(
        f"Price data ready for {len(hist)} stocks; "
        f"{failed} failed or have too little history."
    )

    hist_start = history_start(hist)
    st.session_state["hist_start"] = hist_start
    if warm_bars and not pd.isna(hist_start):
        full_hist = [
            d for d in hist.values()
            if d.index[0] <= hist_start + pd.Timedelta(days=7) and len(d) > warm_bars
        ]
        if full_hist:
            first_ok = pd.Series([d.index[int(warm_bars)] for d in full_hist]).median()
            if cutoff < first_ok:
                msg = (
                    f"The downloaded history starts around {hist_start.date()}. "
                    f"Signals before about {first_ok.date()} are skipped for stocks with a "
                    f"full history, because RSI and PSAR need about {int(warm_bars)} bars "
                    f"to settle."
                )
                if HIST_PERIOD != "10year":
                    msg += (
                        " To look further back, choose '10year' history (experimental) "
                        "or accept the shorter window."
                    )
                st.info(msg)

    rows = []
    last_hit, last_day = {}, {}
    n_err = 0
    first_err = None
    total_h = max(len(hist), 1)
    scan_bar = st.progress(0.0, text=f"Scanning 0/{total_h} stocks")
    for k_scan, (sym, d) in enumerate(hist.items(), 1):
        try:
            d = trim_today(d, include_today)
            sig = ce.signals(compiled, d, customs=CUSTOMS) if use_engine else scan_signal(d)
            last_hit[sym], last_day[sym] = bool(sig.iloc[-1]), d.index[-1]
            vf = valid_from(d, cutoff, hist_start, warm_bars)
            sig = sig[sig & (sig.index >= vf)]
            cmp_ = d["Close"].iloc[-1]
            for date in sig.index:
                px = d.loc[date, "Close"]
                rows.append(
                    {
                        "Date": date.date(),
                        "Symbol": sym,
                        "Name": names.get(sym, sym),
                        "Ticker": f"{sym}.NS",
                        "Signal Price": round(px, 2),
                        "Current Price": round(cmp_, 2),
                        "Change Since Signal %": round((cmp_ - px) / px * 100, 2),
                    }
                )
        except Exception as e:
            n_err += 1
            if first_err is None:
                first_err = f"{sym}: {type(e).__name__}: {e}"
        if k_scan % 50 == 0 or k_scan == total_h:
            scan_bar.progress(k_scan / total_h, text=f"Scanning {k_scan}/{total_h} stocks")
    scan_bar.empty()
    if n_err:
        st.warning(f"{n_err} stock(s) were skipped because of an error. First one: {first_err}")
    if use_engine and last_hit:
        show_live_check(choice, last_hit, last_day, set(hist))

    if not rows:
        st.warning("No signals found in this period. Use 'Check my list' below to see why.")
    else:
        out = pd.DataFrame(rows).sort_values("Date", ascending=False)
        out = out.reset_index(drop=True)
        st.session_state["scan_signals"] = out.copy()  # used by page 3
        st.session_state["scan_strategy"] = choice

        m1, m2, m3 = st.columns(3)
        m1.metric("Total signals", len(out))
        m2.metric("Unique stocks", out["Symbol"].nunique())
        avg_chg = out["Change Since Signal %"].mean()
        m3.metric("Avg change since signal", f"{avg_chg:.2f}%")

        month_key = pd.to_datetime(out["Date"]).dt.to_period("M").astype(str)
        st.caption("Signals per month")
        st.bar_chart(out.groupby(month_key).size())

        q = st.text_input("Search name / ticker")
        show = out
        if q:
            mask = out["Name"].str.contains(q, case=False) | out["Ticker"].str.contains(
                q, case=False
            )
            show = out[mask]

        st.dataframe(
            show.drop(columns=["Symbol"]),
            width="stretch",
            hide_index=True,
            column_config={
                "Change Since Signal %": st.column_config.NumberColumn(format="%.2f%%")
            },
        )
        st.download_button(
            "⬇️ Download CSV", show.to_csv(index=False), "historical_signals.csv"
        )

        if compare_ci:
            st.subheader("Chartink comparison")
            try:
                ci, keys = fetch_chartink_backtest()
                if ci.empty:
                    st.warning(f"Chartink returned no rows. Response keys: {keys}")
                else:
                    lo = ci["Date"].min()
                    hi = ci["Date"].max()
                    in_range = (out["Date"] >= lo) & (out["Date"] <= hi)
                    mine = out[in_range][["Date", "Symbol"]]
                    a = set(map(tuple, mine.values))
                    b = set(map(tuple, ci[["Date", "Symbol"]].drop_duplicates().values))
                    k1, k2, k3 = st.columns(3)
                    k1.metric("Matched", len(a & b))
                    k2.metric("Only in our scan", len(a - b))
                    k3.metric("Only in Chartink", len(b - a))
                    t1, t2 = st.tabs(["Only in our scan", "Only in Chartink"])
                    t1.dataframe(
                        pd.DataFrame(sorted(a - b), columns=["Date", "Symbol"]),
                        hide_index=True,
                        width="stretch",
                    )
                    t2.dataframe(
                        pd.DataFrame(sorted(b - a), columns=["Date", "Symbol"]),
                        hide_index=True,
                        width="stretch",
                    )
            except Exception as e:
                st.warning(
                    f"Chartink comparison failed: {e}. The rest of the page is unaffected."
                )
else:
    st.info(
        "Tip: use test mode (e.g. 50 symbols) for a quick first run, "
        "then set it back to 0 for everything."
    )

if use_engine:
    st.divider()
    st.caption("'Check my list', the debug checker and the calibration work for the built-in scan only.")
    st.stop()

# ---------------- Check my list ----------------
st.divider()
st.subheader("🧪 Check my list – why is a stock missing?")
st.caption(
    "Paste the symbols Chartink gave you. For each one this shows whether the "
    "stock is in the universe, whether Groww has data, and how many days each "
    "condition passed in the period."
)
mylist = st.text_area("Symbols (space, comma or new line separated)", height=120, key="mylist")
if st.button("Diagnose my list"):
    syms = split_symbols(mylist)
    if not syms:
        st.warning("Paste some symbols first.")
    else:
        hist_d, _ = load_history(tuple(syms), True, workers)
        hs_list = st.session_state.get("hist_start")
        if hs_list is None:
            hs_list = history_start(hist_d)
        rows = []
        for s in syms:
            row = {"Symbol": s}
            row["In NSE list"] = "✅" if s in full_uni_syms else "❌ not in list"
            if s not in hist_d:
                row["Groww data"] = "❌ none / too short"
                row["Signals"] = None
                row["Signal dates"] = ""
                row["Band days"] = None
                row["RSI-cross days"] = None
                row["PSAR days"] = None
                row["Band+RSI days"] = None
            else:
                dd = trim_today(hist_d[s], include_today)
                p = scan_parts(dd)
                vf = valid_from(dd, cutoff, hs_list, warm_bars)
                w = p[p.index >= vf]
                dates = [x.strftime("%Y-%m-%d") for x in w[w["Signal"]].index]
                row["Groww data"] = f"✅ {len(dd)} bars"
                row["Signals"] = len(dates)
                row["Signal dates"] = ", ".join(dates)
                row["Band days"] = int(w["BandOK"].sum())
                row["RSI-cross days"] = int(w["RSIcross"].sum())
                row["PSAR days"] = int(w["PSARok"].sum())
                row["Band+RSI days"] = int((w["BandOK"] & w["RSIcross"]).sum())
            rows.append(row)
        diag = pd.DataFrame(rows)
        n_ok = int((diag["Signals"].fillna(0) > 0).sum())
        n_nodata = int(diag["Groww data"].str.startswith("❌").sum())
        k1, k2, k3 = st.columns(3)
        k1.metric("Stocks checked", len(diag))
        k2.metric("Found by our scan", n_ok)
        k3.metric("No Groww data", n_nodata)
        st.dataframe(diag, hide_index=True, width="stretch")

# ---------------- Debug checker ----------------
with st.expander("🔍 Debug checker – inspect one stock day by day"):
    dsym = st.text_input("NSE symbol (e.g. IDEA, CDSL, ABB)").strip().upper()
    ndays = st.slider("Last N trading days", 10, 250, 40)
    if dsym:
        _, d = fetch_history(dsym)
        if d is None:
            st.error("No price data from Groww for this symbol.")
        else:
            view = scan_parts(trim_today(d, include_today)).round(2)
            st.dataframe(
                view.tail(ndays).sort_index(ascending=False), width="stretch"
            )

# ---------------- Calibration ----------------
st.divider()
st.subheader("🎯 Calibrate – which logic variant matches Chartink?")
st.caption(
    "Set test mode to 0 and run the historical scan once first, so prices for "
    "the whole market are cached. Paste the REAL Chartink symbols below. "
    "'Months back' should match the period they came from."
)
real_txt = st.text_area("REAL Chartink symbols (one per line)", height=150, key="real_list")
if st.button("Run calibration"):
    real = set(split_symbols(real_txt))
    if not real:
        st.warning("Paste the real symbols first.")
    else:
        with st.spinner("Testing 12 logic variants on every stock (uses cached prices)..."):
            hist_c, _ = load_history(tuple(uni["Symbol"]), False, workers)
            hs_c = history_start(hist_c)
            found = {}
            counts = {}
            for sym, d in hist_c.items():
                d = trim_today(d, include_today)
                try:
                    vs = variant_signals(d)
                except Exception:
                    continue
                for k, s in vs.items():
                    n = int(s[s.index >= valid_from(d, cutoff, hs_c, warm_bars)].sum())
                    if n:
                        found.setdefault(k, set()).add(sym)
                        counts[k] = counts.get(k, 0) + n

        real_data = real & set(hist_c)
        missing_data = ", ".join(sorted(real - set(hist_c))) or "none"
        st.caption(
            f"Real symbols: {len(real)} | with Groww data: {len(real_data)} | "
            f"without data: {missing_data}"
        )
        rows = []
        for k in itertools.product(W_NAMES, R_NAMES, P_NAMES):
            S = found.get(k, set())
            hit = S & real_data
            rec = len(hit) / len(real_data) if real_data else 0
            prec = len(hit) / len(S) if S else 0
            f1 = 2 * rec * prec / (rec + prec) if (rec + prec) else 0
            rows.append(
                {
                    "Weekly range": k[0],
                    "RSI": k[1],
                    "PSAR": k[2],
                    "Our unique stocks": len(S),
                    "Total signals": counts.get(k, 0),
                    "Matched real": len(hit),
                    "Recall %": round(rec * 100, 1),
                    "Precision %": round(prec * 100, 1),
                    "F1": round(f1, 3),
                }
            )
        res = pd.DataFrame(rows).sort_values("F1", ascending=False)
        res = res.reset_index(drop=True)
        st.dataframe(res, hide_index=True, width="stretch")

        best = (res.loc[0, "Weekly range"], res.loc[0, "RSI"], res.loc[0, "PSAR"])
        S = found.get(best, set())
        st.success(f"Best variant: {best[0]} + {best[1]} + {best[2]}")
        e1, e2 = st.columns(2)
        e1.text_area(
            "Real symbols MISSED by best variant",
            "\n".join(sorted(real_data - S)),
            height=200,
        )
        e2.text_area(
            "Extra symbols in ours (not in real list)",
            "\n".join(sorted(S - real)),
            height=200,
        )
