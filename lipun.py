"""
Page 1 - Chartink Live Scanner  (start the app with:  streamlit run lipun.py)

Several Chartink strategies at once + bullish Fibonacci retracement/extension with swing points
found automatically, and a TRADE / WAIT result per stock.

Connection to the other pages (everything stays in YOUR browser session, nothing is shared):
  * the strategy list you build here is what page 2 offers for back-testing, and nothing else
  * every strategy that runs here has its clause remembered for page 2
  * "Back-test over history" below opens page 2 with the chosen strategy,
    and page 2 hands its signals on to page 3 (performance)
  * every visitor starts with an empty list; download it to keep it, load it next time.
"""
import re
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

import chartink_engine as ce
from chartink_tools import (clause_for, customs_from_json, empty_strats, fetch_chartink, named_rows,
                            remember_clause, strats_from_json, strats_to_json)

st.set_page_config(page_title="Chartink Live Scanner", page_icon="📈", layout="wide")

# Newer Streamlit replaced use_container_width=True with width="stretch"; support both.
try:
    _v = tuple(int(x) for x in st.__version__.split(".")[:2])
except Exception:
    _v = (0, 0)
STRETCH = {"width": "stretch"} if _v >= (1, 50) else {"use_container_width": True}

# clauses of the strategies this visitor has run (lives in the session, not on the server)
CLAUSES = st.session_state.setdefault("clauses", {})
# formulas of Chartink custom functions (the ⚡ ones), entered on the back-test page
CUSTOMS = st.session_state.setdefault("customs", {})


# ----------------------------------------------------------------- Chartink
@st.cache_data(ttl=300, show_spinner=False)
def run_chartink(link: str = "", clause: str = "") -> tuple[pd.DataFrame, str]:
    return fetch_chartink(link=link, clause=clause)


# --------------------------------------------------------------- Indicators
def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    h, l, c = df["High"], df["Low"], df["Close"]
    up, dn = h.diff(), -l.diff()
    plus = np.where((up > dn) & (up > 0), up, 0.0)
    minus = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / n, adjust=False).mean()
    pdi = 100 * pd.Series(plus, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / atr
    mdi = 100 * pd.Series(minus, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean()


@st.cache_data(ttl=900, show_spinner=False)
def price_history(symbol: str, period: str = "1y") -> pd.DataFrame:
    df = yf.download(f"{symbol}.NS", period=period, interval="1d",
                     auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


# ------------------------------------------------- Swing points & Fibonacci
RET_RATIOS = (0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0)
RET_COLORS = ["#ef4444", "#f97316", "#eab308", "#22c55e", "#14b8a6", "#3b82f6", "#a855f7"]
RET_COLOR = dict(zip(RET_RATIOS, RET_COLORS))
EXT_CHOICES = [1.0, 1.272, 1.414, 1.618, 2.0, 2.618]
EXT_COLORS = ["#38bdf8", "#f472b6", "#a3e635", "#fb923c", "#c084fc", "#2dd4bf"]
LEVEL_CHOICES = [0.236, 0.382, 0.5, 0.618, 0.786]


def pivots(h: pd.DataFrame, win: int):
    lo, hi = h["Low"].to_numpy(), h["High"].to_numpy()
    pl, ph_ = [], []
    for i in range(win, len(h) - win):
        if lo[i] == lo[i - win:i + win + 1].min():
            pl.append(i)
        if hi[i] == hi[i - win:i + win + 1].max():
            ph_.append(i)
    return pl, ph_


def auto_abc(h: pd.DataFrame, lookback: int, win: int):
    """Suggested bullish A (swing low) -> B (swing high) -> C (higher-low pullback). Used only as a default."""
    w = h.tail(lookback)
    n = len(w)
    if n < 2 * win + 5:
        return None
    lows, highs = w["Low"].to_numpy(), w["High"].to_numpy()
    pl, ph_ = pivots(w, win)
    if not ph_:
        return None
    ib = max(ph_, key=lambda i: highs[i])
    if ib < 1 or ib >= n - 1:
        return None
    left = [i for i in pl if i < ib]
    ia = min(left, key=lambda i: lows[i]) if left else int(np.argmin(lows[:ib]))
    ic = ib + 1 + int(np.argmin(lows[ib + 1:]))
    if lows[ic] <= lows[ia]:
        return None
    return w.index[ia], w.index[ib], w.index[ic]


def points_from_dates(h: pd.DataFrame, a_dt, b_dt, c_dt):
    """A = Low on a_dt, B = High on b_dt, C = Low on c_dt. Returns (points | None, message)."""
    try:
        a, b, c = float(h.at[a_dt, "Low"]), float(h.at[b_dt, "High"]), float(h.at[c_dt, "Low"])
    except Exception:
        return None, "Chosen dates were not found in the price data."
    if not (a_dt < b_dt < c_dt):
        return None, "Dates must be in order: A (earliest) < B < C (latest)."
    if c <= a:
        return None, "C must be a higher low: C's low has to stay above A's low."
    if b <= c:
        return None, "B (swing high) must be above C (pullback low)."
    return {"A": a, "B": b, "C": c, "a_dt": a_dt, "b_dt": b_dt, "c_dt": c_dt}, ""


def retr_price(p: dict, ratio: float) -> float:
    """Bullish retracement: measured down from B toward A."""
    return p["B"] - (p["B"] - p["A"]) * ratio


def ext_price(p: dict, ratio: float) -> float:
    """3-point extension: projected up from C by (B - A) * ratio."""
    return p["C"] + (p["B"] - p["A"]) * ratio


@st.cache_data(ttl=900, show_spinner=False)
def analyze_symbol(symbol: str, lookback: int, win: int, dma1: int, dma2: int):
    h = price_history(symbol)
    if h is None or len(h) < 40:
        return None
    c = h["Close"]

    def ma(n):
        return float(c.rolling(n).mean().iloc[-1]) if len(c) >= n else np.nan

    return {
        "close": float(c.iloc[-1]),
        "vol": float(h["Volume"].iloc[-1]),
        "rsi": float(rsi(c).iloc[-1]),
        "adx": float(adx(h).iloc[-1]),
        "dma1": ma(dma1),
        "dma2": ma(dma2),
        "auto": auto_abc(h, lookback, win),
    }


def get_points(sym: str, info):
    """Automatic bullish A -> B -> C for a stock. Returns (points | None, message)."""
    if info and info.get("auto"):
        p, _ = points_from_dates(price_history(sym), *info["auto"])
        if p:
            return p, ""
    return None, "No valid bullish A→B→C setup found"


def _f(x, d=1):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:,.{d}f}"


RULE_KEYS = ("use_rsi", "use_adx", "use_dma1", "use_dma2", "use_vol", "use_fib")


def evaluate(info, vol, pts, pts_msg: str, cfg: dict) -> dict:
    res = {"Price": np.nan, "RSI": np.nan, "ADX": np.nan, "DMA 1": np.nan, "DMA 2": np.nan,
           "Fib Price": np.nan, "ext": {}, "Result": "NO DATA", "Why": ""}
    if info is None:
        res["Why"] = "No price data"
        return res
    price, r_, a_ = info["close"], info["rsi"], info["adx"]
    res.update({"Price": price, "RSI": r_, "ADX": a_, "DMA 1": info["dma1"], "DMA 2": info["dma2"]})
    if pts:
        res["Fib Price"] = retr_price(pts, cfg["level"])
        res["ext"] = {k: ext_price(pts, k) for k in cfg["ext_ratios"]}
    try:
        v = float(vol)
        if np.isnan(v):
            raise ValueError
    except Exception:
        v = info["vol"]

    if not any(cfg[k] for k in RULE_KEYS):
        res.update({"Result": "NO RULES", "Why": "Tick at least one trade rule in the sidebar"})
        return res

    why = []
    if cfg["use_rsi"] and not (r_ > cfg["rsi_min"]):
        why.append(f"RSI {_f(r_)} not > {cfg['rsi_min']:g}")
    if cfg["use_adx"] and not (a_ > cfg["adx_min"]):
        why.append(f"ADX {_f(a_)} not > {cfg['adx_min']:g}")
    if cfg["use_dma1"] and not (price > info["dma1"]):
        why.append(f"Price {_f(price)} not > DMA {cfg['dma1']} ({_f(info['dma1'])})")
    if cfg["use_dma2"] and not (price > info["dma2"]):
        why.append(f"Price {_f(price)} not > DMA {cfg['dma2']} ({_f(info['dma2'])})")
    if cfg["use_vol"] and v < cfg["min_vol"]:
        why.append(f"Volume {v:,.0f} < {cfg['min_vol']:,.0f}")
    if cfg["use_fib"]:
        if pts is None:
            why.append(pts_msg)
        elif not price > res["Fib Price"]:
            why.append(f"Price {_f(price)} not > Fib {cfg['level']:g} ({_f(res['Fib Price'])})")
    res["Result"] = "WAIT" if why else "TRADE"
    res["Why"] = "; ".join(why)
    return res


def make_table(base: pd.DataFrame, ana: dict, cfg: dict) -> pd.DataFrame:
    d1, d2 = f"DMA 1 ({cfg['dma1']})", f"DMA 2 ({cfg['dma2']})"
    rows = []
    for _, r in base.iterrows():
        s = r["Symbol"]
        if s in ana:
            info = ana[s]
            try:
                pts, msg = get_points(s, info) if info else (None, "")
            except Exception:
                pts, msg = None, "Could not read price data"
            res = evaluate(info, r.get("Volume"), pts, msg, cfg)
        else:
            res = evaluate(None, None, None, "", cfg)
            res.update({"Result": "NOT CHECKED",
                        "Why": "Beyond the 'max stocks to analyse' limit (raise it in the sidebar)"})
        row = {"Symbol": s, "Name": r.get("Name", ""), "Selected Fib Level": cfg["level"],
               "Fib Price": res["Fib Price"], "Price": res["Price"], "RSI": res["RSI"], "ADX": res["ADX"],
               d1: res["DMA 1"], d2: res["DMA 2"], "Volume": r.get("Volume")}
        for k in cfg["ext_ratios"]:
            row[f"Ext {k:g}"] = res["ext"].get(k, np.nan)
        row["Result"] = res["Result"]
        row["Why WAIT"] = "" if res["Result"] == "TRADE" else res["Why"]
        for extra in ("% Chg", "Strategies", "Count"):
            if extra in base.columns:
                row[extra] = r[extra]
        rows.append(row)
    out = pd.DataFrame(rows)

    drop = []
    if not cfg["use_fib"]:
        drop += ["Selected Fib Level", "Fib Price"]
    if not cfg["use_rsi"]:
        drop.append("RSI")
    if not cfg["use_adx"]:
        drop.append("ADX")
    if not cfg["use_dma1"]:
        drop.append(d1)
    if not cfg["use_dma2"]:
        drop.append(d2)
    if not cfg["use_ext"]:
        drop += [c for c in out.columns if c.startswith("Ext ")]
    out = out.drop(columns=[c for c in drop if c in out.columns])

    order = {"TRADE": 0, "WAIT": 1, "NO RULES": 2, "NO DATA": 3, "NOT CHECKED": 4}
    out["_o"] = out["Result"].map(order)
    has_count = "Count" in out.columns
    out = out.sort_values(["_o"] + (["Count"] if has_count else []),
                          ascending=[True] + ([False] if has_count else []),
                          kind="stable").drop(columns="_o").reset_index(drop=True)
    return out


def style_table(df: pd.DataFrame):
    colors = {"TRADE": "background-color:#16a34a;color:white;font-weight:bold",
              "WAIT": "background-color:#f59e0b;color:black;font-weight:bold",
              "NO RULES": "background-color:#6b7280;color:white",
              "NO DATA": "background-color:#6b7280;color:white",
              "NOT CHECKED": "background-color:#6b7280;color:white"}
    sty = df.style
    fn = sty.map if hasattr(sty, "map") else sty.applymap
    sty = fn(lambda v: colors.get(v, ""), subset=["Result"])
    fmts = {"Selected Fib Level": "{:g}", "Fib Price": "{:,.2f}", "Price": "{:,.2f}", "RSI": "{:.1f}",
            "ADX": "{:.1f}", "Volume": "{:,.0f}", "% Chg": "{:.2f}"}
    for c in df.columns:
        if c.startswith(("DMA", "Ext ")):
            fmts[c] = "{:,.2f}"
    return sty.format({k: v for k, v in fmts.items() if k in df.columns}, na_rep="-")


def stock_chart(sym: str, pts, cfg: dict):
    full = price_history(sym)
    h = full.tail(max(cfg["lookback"] + 20, 120))
    cmp_ = float(full["Close"].iloc[-1])
    level = cfg["level"]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.74, 0.26], vertical_spacing=0.04)
    fig.add_trace(go.Candlestick(x=h.index, open=h["Open"], high=h["High"], low=h["Low"],
                                 close=h["Close"], name=sym), row=1, col=1)
    for n, col, nm in ((cfg["dma1"], "#38bdf8", "DMA 1"), (cfg["dma2"], "#f59e0b", "DMA 2")):
        fig.add_trace(go.Scatter(x=h.index, y=full["Close"].rolling(n).mean().reindex(h.index),
                                 name=f"{nm} ({n})", line=dict(width=1.3, color=col)), row=1, col=1)
    ymin, ymax = float(h["Low"].min()), float(h["High"].max())
    fib_rows = []

    if pts and (cfg["use_fib"] or cfg["use_ext"]):
        A, B, C = pts["A"], pts["B"], pts["C"]
        x_end = h.index[-1]
        x_b = max(pts["b_dt"], h.index[0])
        x_c = max(pts["c_dt"], h.index[0])
        ymin, ymax = min(ymin, A), max(ymax, B)

        fig.add_trace(go.Scatter(
            x=[pts["a_dt"], pts["b_dt"], pts["c_dt"]], y=[A, B, C], mode="lines+markers+text",
            text=[f"A {A:,.1f}", f"B {B:,.1f}", f"C {C:,.1f}"],
            textposition=["bottom center", "top center", "bottom center"], textfont=dict(size=13),
            line=dict(color="#facc15", width=1.5, dash="dot"),
            marker=dict(size=11, color="#facc15", line=dict(width=1.5, color="white")),
            showlegend=False), row=1, col=1)

        if cfg["use_fib"]:
            for r in sorted(set(RET_RATIOS) | {round(level, 4)}):
                y = retr_price(pts, r)
                sel = abs(r - level) < 1e-3
                col = "#facc15" if sel else RET_COLOR.get(r, "#94a3b8")
                fig.add_shape(type="line", xref="x", yref="y", x0=x_b, x1=x_end, y0=y, y1=y,
                              line=dict(color=col, width=3.5 if sel else 1.3, dash="solid" if sel else "dash"))
                fig.add_annotation(xref="paper", yref="y", x=1.0, y=y, xanchor="left", showarrow=False,
                                   text=f"<b>★ {r * 100:.1f}%  {y:,.1f}</b>" if sel else f"{r * 100:.1f}%  {y:,.1f}",
                                   font=dict(color="black" if sel else "white", size=12),
                                   bgcolor=col, borderpad=3)
                fib_rows.append({"Type": "Retracement", "Level": f"{r * 100:.1f}%", "Price": round(y, 2),
                                 "vs CMP %": round((y / cmp_ - 1) * 100, 2), "Selected": "◀" if sel else ""})
        if cfg["use_ext"]:
            for k, r in enumerate(sorted(cfg["ext_ratios"])):
                y = ext_price(pts, r)
                col = EXT_COLORS[k % len(EXT_COLORS)]
                ymax = max(ymax, y)
                fig.add_shape(type="line", xref="x", yref="y", x0=x_c, x1=x_end, y0=y, y1=y,
                              line=dict(color=col, width=2, dash="dot"))
                fig.add_annotation(xref="paper", yref="y", x=1.0, y=y, xanchor="left", showarrow=False,
                                   text=f"<b>Ext {r:g}  {y:,.1f}</b>", font=dict(color="black", size=12),
                                   bgcolor=col, borderpad=3)
                fib_rows.append({"Type": "Extension", "Level": f"{r:g}", "Price": round(y, 2),
                                 "vs CMP %": round((y / cmp_ - 1) * 100, 2), "Selected": ""})

    rsi_full = rsi(full["Close"]).reindex(h.index)
    fig.add_trace(go.Scatter(x=h.index, y=rsi_full, name="RSI 14", line=dict(color="#a78bfa")), row=2, col=1)
    fig.add_hline(y=70, line_dash="dash", line_width=0.8, opacity=0.6, row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_width=0.8, opacity=0.6, row=2, col=1)
    if cfg["use_rsi"]:
        fig.add_hline(y=cfg["rsi_min"], line_dash="dot", line_width=1.2, line_color="#facc15", row=2, col=1)

    pad = (ymax - ymin) * 0.04 or 1.0
    fig.update_yaxes(range=[ymin - pad, ymax + pad], tickformat=",.0f", row=1, col=1)
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    has_labels = bool(fib_rows)
    fig.update_layout(height=720, xaxis_rangeslider_visible=False,
                      margin=dict(l=10, r=170 if has_labels else 20, t=30, b=10),
                      legend=dict(orientation="h", y=1.05))
    return fig, (pd.DataFrame(fib_rows) if fib_rows else None)


# ------------------------------------------------------------- Multi-strategy
def run_all(todo: list):
    """todo = [{'name', 'value', 'run'}, ...] from chartink_tools.named_rows."""
    results, errors = {}, {}
    bar = st.progress(0.0, text="Running strategies...")
    for i, r in enumerate(todo):
        name, val = r["name"], r["value"]
        bar.progress(i / len(todo), text=f"Running {name}...")
        try:
            if val.lower().startswith("http"):
                df, used = run_chartink(link=val)
            else:
                df, used = run_chartink(clause=val)
            results[name] = (df, used)
            remember_clause(CLAUSES, val, used)  # page 2 can now back-test it without any network call
        except Exception as e:
            errors[name] = str(e)
        time.sleep(0.6)  # be gentle with Chartink
    bar.empty()
    return results, errors


def combine(results: dict) -> pd.DataFrame:
    frames = []
    for name, (df, _) in results.items():
        if not df.empty:
            d = df.copy()
            d["Strategy"] = name
            frames.append(d)
    if not frames:
        return pd.DataFrame()
    all_ = pd.concat(frames, ignore_index=True)
    base = all_.drop_duplicates("Symbol").drop(columns="Strategy")
    grp = all_.groupby("Symbol", sort=False)["Strategy"]
    info = pd.DataFrame({"Strategies": grp.agg(", ".join), "Count": grp.nunique()}).reset_index()
    out = base.merge(info, on="Symbol")
    return out.sort_values(["Count", "Symbol"], ascending=[False, True]).reset_index(drop=True)


# ---------------------------------------------------------------------- UI
st.title("📈 Chartink Live Scanner")
st.caption("Run several Chartink strategies → apply your trade rules → TRADE / WAIT per stock. "
           "Then back-test any strategy over history on the next page.")

with st.sidebar:
    st.header("Trade rules")
    st.caption("Tick the rules you want. A stock is TRADE only when every ticked rule passes.")

    r1, r2 = st.columns([3, 2])
    use_rsi = r1.checkbox("RSI  >", value=True, key="use_rsi")
    rsi_min = r2.number_input("RSI", 0.0, 100.0, 60.0, 1.0, key="rsi_min",
                              label_visibility="collapsed", disabled=not use_rsi)
    r1, r2 = st.columns([3, 2])
    use_adx = r1.checkbox("ADX  >", value=True, key="use_adx")
    adx_min = r2.number_input("ADX", 0.0, 100.0, 25.0, 1.0, key="adx_min",
                              label_visibility="collapsed", disabled=not use_adx)
    r1, r2 = st.columns([3, 2])
    use_dma1 = r1.checkbox("Price > DMA 1", value=False, key="use_dma1")
    dma1 = r2.number_input("DMA 1 period", min_value=2, max_value=400, value=20, step=1, key="dma1",
                           label_visibility="collapsed", disabled=not use_dma1)
    r1, r2 = st.columns([3, 2])
    use_dma2 = r1.checkbox("Price > DMA 2", value=False, key="use_dma2")
    dma2 = r2.number_input("DMA 2 period", min_value=2, max_value=400, value=50, step=1, key="dma2",
                           label_visibility="collapsed", disabled=not use_dma2)
    r1, r2 = st.columns([3, 2])
    use_vol = r1.checkbox("Volume  ≥", value=False, key="use_vol")
    min_vol = r2.number_input("Min volume", min_value=0, value=100000, step=50000, key="min_vol",
                              label_visibility="collapsed", disabled=not use_vol)

    use_fib = st.checkbox("Fib retracement level  (price > level)", value=True, key="use_fib")
    lvl_choice = st.selectbox("Level", ["0.236", "0.382", "0.5", "0.618", "0.786", "Custom"], index=3,
                              key="lvl_choice", label_visibility="collapsed", disabled=not use_fib)
    if lvl_choice == "Custom":
        level = st.number_input("Custom level", 0.05, 1.0, 0.65, 0.005, format="%.3f",
                                key="lvl_custom", disabled=not use_fib)
    else:
        level = float(lvl_choice)

    use_ext = st.checkbox("Extension target  (shown in table + chart)", value=True, key="use_ext")
    ext_ratios = st.multiselect("Extension ratios", EXT_CHOICES, default=[1.272, 1.618], key="ext_ratios",
                                label_visibility="collapsed", disabled=not use_ext)

    if not any([use_rsi, use_adx, use_dma1, use_dma2, use_vol, use_fib]):
        st.warning("Tick at least one rule to get TRADE / WAIT results.")

    st.header("Swing detection (automatic)")
    st.caption("Used for the Fibonacci retracement and extension: A = swing low, B = swing high, "
               "C = higher-low pullback.")
    lookback = st.slider("Lookback (days)", 40, 250, 120, 10)
    win = st.slider("Pivot window (bars each side)", 2, 10, 5)
    max_ind = st.slider("Max stocks to analyse", 10, 300, 100, 10)
    st.markdown("---")
    if st.button("🔄 Clear cache / refresh"):
        st.cache_data.clear()
        for k in ("ana", "ana_key"):
            st.session_state.pop(k, None)
        st.rerun()

cfg = dict(use_rsi=use_rsi, rsi_min=rsi_min, use_adx=use_adx, adx_min=adx_min,
           use_dma1=use_dma1, dma1=int(dma1), use_dma2=use_dma2, dma2=int(dma2),
           use_vol=use_vol, min_vol=min_vol, use_fib=use_fib, level=level,
           use_ext=use_ext, ext_ratios=list(ext_ratios), lookback=lookback, win=win)

if "strats" not in st.session_state:
    st.session_state["strats"] = empty_strats()  # every visitor starts fresh
if "editor_v" not in st.session_state:
    st.session_state["editor_v"] = 0

st.subheader("Strategies")
st.caption("Paste a Chartink link (starts with http) **or** a scan clause in the last column. "
           "Add rows with the empty row at the bottom; select a row and press Delete to remove it.")
edited = st.data_editor(
    st.session_state["strats"],
    num_rows="dynamic", **STRETCH, hide_index=True, key=f"strat_editor_{st.session_state['editor_v']}",
    column_config={
        "Run": st.column_config.CheckboxColumn("Run", default=True, width="small"),
        "Name": st.column_config.TextColumn("Name", width="medium"),
        "Link or clause": st.column_config.TextColumn("Link or clause", width="large"),
    },
)
with st.expander("How to get a scan clause from Chartink (30 seconds)"):
    st.markdown(
        "1. Open your scan on chartink.com and click **Run Scan**.\n"
        "2. Press **F12** → **Network** tab → filter **Fetch/XHR**.\n"
        "3. Click **Run Scan** again → click the request named **process**.\n"
        "4. Open **Payload** → copy the whole **scan_clause** value and paste it in the table."
    )

c1, c2, _ = st.columns([1, 1.4, 3.6])
run_clicked = c1.button("🚀 Run all", type="primary")
c2.download_button(
    "💾 Download my list", strats_to_json(edited.fillna({"Run": True, "Name": "", "Link or clause": ""}), CUSTOMS),
    "my_strategies.json", "application/json",
    help="Your list exists only in this browser session. Download it to keep it.",
)
with st.expander("Load a list I downloaded earlier"):
    up = st.file_uploader("my_strategies.json", type="json", key="strat_upload")
    if up is not None and st.session_state.get("strat_upload_done") != (up.name, up.size):
        try:
            _text = up.getvalue().decode("utf-8")
            st.session_state["strats"] = strats_from_json(_text)
            CUSTOMS.update(customs_from_json(_text))
            st.session_state["strat_upload_done"] = (up.name, up.size)
            st.session_state["editor_v"] += 1  # a new editor key so the table shows the loaded list
            st.rerun()
        except ValueError as e:
            st.error(f"Could not load that file: {e}")
st.caption("🔒 Your strategies are private to this browser session. Nobody else who opens the app sees them.")

if run_clicked:
    edited = edited.fillna({"Run": True, "Name": "", "Link or clause": ""})
    todo = [r for r in named_rows(edited) if r["run"]]
    if not todo:
        st.warning("Tick at least one strategy that has a link or clause.")
    else:
        st.session_state["strats"] = edited.reset_index(drop=True)
        st.session_state["multi"] = run_all(todo)
        st.session_state.pop("ana_key", None)

# ------------------------------------------------ connection to the next page
st.divider()
st.subheader("📅 Back-test a strategy over history")
bt_rows = named_rows(edited.fillna({"Run": True, "Name": "", "Link or clause": ""}))
if not bt_rows:
    st.caption("Add a strategy above, then pick it here to see which stocks satisfied it over the past months.")
else:
    bt_pick = st.selectbox("Strategy to back-test", [r["name"] for r in bt_rows], key="bt_pick")
    bt_row = next(r for r in bt_rows if r["name"] == bt_pick)
    bt_clause, bt_note = clause_for(CLAUSES, bt_row["value"], allow_fetch=False)
    bt_ok = False
    if bt_clause is None:
        st.info(bt_note)
    else:
        bt_ok, bt_msg, bt_ignored = ce.check_clause(bt_clause, CUSTOMS, allow_missing=True)
        if bt_ok:
            _need = [cid for cid, _p in ce.custom_refs(ce.compile_clause(bt_clause))
                     if not str(CUSTOMS.get(cid, "")).strip()]
            if _need:
                st.info("This strategy uses Chartink function(s) " + ", ".join(_need) +
                        " (the ⚡ ones). You enter their formulas on the next page.")
            st.success("✅ This strategy can be back-tested.")
            if bt_ignored:
                st.caption("Ignored (stock lists we do not have, exclusions only): "
                           + ", ".join("{" + g + "}" for g in bt_ignored))
        else:
            st.warning(f"⚠️ Cannot be back-tested yet: {bt_msg}")
    if st.button("➡️ Open Historical Signals with this strategy", disabled=not bt_ok):
        st.session_state["strats"] = edited.fillna({"Run": True, "Name": "", "Link or clause": ""}).reset_index(drop=True)
        st.session_state["bt_strategy"] = bt_pick
        st.switch_page("pages/2_Historical_Signals.py")

if "multi" in st.session_state:
    results, errors = st.session_state["multi"]

    for name, msg in errors.items():
        st.error(f"**{name}** failed: {msg}")
    if not results:
        st.stop()

    combined = combine(results)
    if combined.empty:
        st.info("No stocks match any of the strategies right now.")
        st.stop()

    # ---- indicators + automatic swing points for every matched stock (cached)
    syms = combined["Symbol"].tolist()[:max_ind]
    key = (tuple(syms), lookback, win, cfg["dma1"], cfg["dma2"])
    if st.session_state.get("ana_key") != key:
        ana_new = {}
        bar = st.progress(0.0, text="Analysing stocks...")
        for i, s in enumerate(syms):
            try:
                ana_new[s] = analyze_symbol(s, lookback, win, cfg["dma1"], cfg["dma2"])
            except Exception:
                ana_new[s] = None
            bar.progress((i + 1) / len(syms), text=f"Analysing stocks... {i + 1}/{len(syms)}")
        bar.empty()
        st.session_state["ana"], st.session_state["ana_key"] = ana_new, key
    ana = st.session_state["ana"]

    table = make_table(combined, ana, cfg)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Strategies run", len(results))
    m2.metric("Unique stocks", len(table))
    m3.metric("In 2+ strategies", int((combined["Count"] > 1).sum()))
    m4.metric("TRADE", int((table["Result"] == "TRADE").sum()))

    parts = []
    if use_rsi:
        parts.append(f"RSI > {rsi_min:g}")
    if use_adx:
        parts.append(f"ADX > {adx_min:g}")
    if use_dma1:
        parts.append(f"price > DMA {cfg['dma1']}")
    if use_dma2:
        parts.append(f"price > DMA {cfg['dma2']}")
    if use_vol:
        parts.append(f"volume ≥ {min_vol:,}")
    if use_fib:
        parts.append(f"price > Fib {level:g} level")
    st.caption("TRADE = " + ("  AND  ".join(parts) if parts else "(no rules ticked)"))

    only_trade = st.checkbox("Show only TRADE", value=False)
    tabs = st.tabs(["🧩 Combined"] + list(results.keys()))

    with tabs[0]:
        only_multi = st.checkbox("Only stocks in 2+ strategies", value=False)
        view = table
        if only_trade:
            view = view[view["Result"] == "TRADE"]
        if only_multi:
            view = view[view["Count"] > 1]
        st.dataframe(style_table(view), **STRETCH, hide_index=True)
        st.download_button("⬇️ Download combined CSV", view.to_csv(index=False).encode(),
                           "chartink_combined.csv", "text/csv")

    for tab, (name, (df, used)) in zip(tabs[1:], results.items()):
        with tab:
            with st.expander("Scan clause used"):
                st.code(used, language="text")
            ok_bt, msg_bt, _ = ce.check_clause(used, CUSTOMS, allow_missing=True)
            st.caption("Back-test: " + ("✅ can be back-tested on the next page" if ok_bt else f"⚠️ not yet ({msg_bt})"))
            if df.empty:
                st.info("No stocks match this strategy right now.")
            else:
                v = table[table["Symbol"].isin(df["Symbol"])]
                if only_trade:
                    v = v[v["Result"] == "TRADE"]
                st.success(f"{len(df)} stocks matched")
                st.dataframe(style_table(v), **STRETCH, hide_index=True)
                st.download_button("⬇️ Download CSV", v.to_csv(index=False).encode(),
                                   f"chartink_{re.sub(r'[^A-Za-z0-9]+', '_', name)}.csv", "text/csv",
                                   key=f"dl_{name}")

    # ------------------------------------------------------------------ chart
    st.subheader("📊 Chart")
    sym = st.selectbox("Stock", table["Symbol"].tolist(), key="panel_sym")
    try:
        full = price_history(sym)
        if len(full) < 40:
            raise ValueError("not enough price data")
        info = ana.get(sym) or analyze_symbol(sym, lookback, win, cfg["dma1"], cfg["dma2"])
        pts, pmsg = get_points(sym, info)
        vol_map = dict(zip(combined["Symbol"], combined["Volume"]))
        res = evaluate(info, vol_map.get(sym), pts, pmsg, cfg)
        if res["Result"] == "TRADE":
            st.success(f"**{sym}: TRADE**  ·  RSI {_f(res['RSI'])}  ·  ADX {_f(res['ADX'])}  ·  "
                       f"Price {_f(res['Price'], 2)}")
        else:
            st.warning(f"**{sym}: {res['Result']}**  ·  {res['Why']}")
        if pts is None and (use_fib or use_ext):
            st.info(f"{pmsg}. Try a longer lookback or a smaller pivot window in the sidebar.")
        fig, fib_df = stock_chart(sym, pts, cfg)
        st.plotly_chart(fig, **STRETCH)
        if fib_df is not None:
            st.dataframe(fib_df, **STRETCH, hide_index=True)
    except Exception as e:
        st.warning(f"Could not draw chart for {sym}: {e}")
