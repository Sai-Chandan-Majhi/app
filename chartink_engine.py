"""Chartink clause engine.

Turns a Chartink scan clause such as

    ( {cash} ( daily close > daily sma( close , 20 ) and daily rsi( 14 ) > 60 ) )

into a True/False value for EVERY day of a stock's price history, so a strategy that
runs live on page 1 can be back-tested over the past months on page 2.

Only things whose meaning is certain are supported. Anything else raises `Unsupported`
with the exact word that is the problem, so a strategy is never run with a wrong meaning.

    daily / weekly / monthly   close open high low volume
    N days ago / N candles ago / N weeks ago / latest
    max( n , series )  min( n , series )  sma( series , n )  ema( series , n )  wma( series , n )
    rsi( n )  atr( n )  adx( n )  parabolic sar( start , step , max )
    macd line / macd signal / macd histogram ( 26 , 12 , 9 )
    upper / middle / lower bollinger band( period , width )
    timeframe or "N candles ago" in front of a quoted expression:  latest "( close - 1 candle ago close ) * 100"
    abs( x )   least( a , b , ... )   greatest( a , b , ... )
    ^13657('output'='val')^   a Chartink custom function: you give its formula, the engine then evaluates it
    + - * /   ( )   < > <= >= = !=   crosses above / crosses below   and  or  not( )
    {cash} ( ... )                        (all cash stocks)
    {group id} not( ... )                 (an exclusion list we do not have: ignored, reported)

Weekly and monthly values use the WHOLE calendar week / month that contains the day,
which is what matched Chartink's own historical results in our calibration.
"""
import re

import numpy as np
import pandas as pd


class Unsupported(Exception):
    """The clause uses something this engine cannot evaluate with certainty."""


# ------------------------------------------------------------------ tokens
_TOKEN = re.compile(
    r'\s*(?:(\{[^}]*\})|(\^\d+\([^)]*\)\^)|(\d+\.?\d*|\.\d+)|([A-Za-z_%][A-Za-z_%0-9]*)|(<=|>=|!=|==|<|>|=|\+|-|\*|/|\(|\)|,|"))'
)
UNITS = {"day", "days", "candle", "candles", "week", "weeks", "month", "months"}
TFS = {"daily", "weekly", "monthly"}
INTRADAY = {"min", "mins", "minute", "minutes", "hour", "hours"}
FIELDS = {"open", "high", "low", "close", "volume"}
FUNCS = {  # name -> argument pattern: n = a plain number, s = a series
    ("max",): "ns", ("min",): "ns",
    ("sma",): "sn", ("ema",): "sn", ("wma",): "sn",
    ("rsi",): "n", ("atr",): "n", ("adx",): "n",
    ("parabolic", "sar"): "nnn",
    ("abs",): "s", ("least",): "s+", ("greatest",): "s+",
    ("macd", "line"): "nnn", ("macd", "signal"): "nnn", ("macd", "histogram"): "nnn",
    ("upper", "bollinger", "band"): "nn", ("middle", "bollinger", "band"): "nn",
    ("lower", "bollinger", "band"): "nn",
}
KNOWN_UNSUPPORTED = {
    "count", "countstreak", "round", "floor", "ceil",
    "supertrend", "stochastic", "cci", "mfi", "vwap", "ichimoku", "aroon",
    "williams", "obv", "sum", "count", "number", "average", "avg", "pivot", "fibonacci", "donchian",
    "keltner", "psar", "sar", "up", "down", "gap", "ago_of", "highest", "lowest",
}


def tokenize(text):
    out, pos = [], 0
    text = text.strip()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m or m.end() == pos:
            raise Unsupported(f"cannot read the clause near '{text[pos:pos + 30]}' (character {pos + 1} of {len(text)})")
        group, custom, num, word, op = m.groups()
        if group is not None:
            out.append(("group", group))
        elif custom is not None:
            out.append(("custom", custom))
        elif num is not None:
            out.append(("num", num))
        elif word is not None:
            out.append(("word", word.lower()))
        else:
            out.append(("op", op))
        pos = m.end()
    return out


# ------------------------------------------------------------------ parser
class _Parser:
    def __init__(self, toks):
        self.t = toks
        self.i = 0
        self.ignored = []

    def peek(self, k=0):
        j = self.i + k
        return self.t[j] if j < len(self.t) else (None, None)

    def next(self):
        tok = self.peek()
        self.i += 1
        return tok

    def at_word(self, w):
        return self.peek() == ("word", w)

    def expect_op(self, op):
        if self.peek() != ("op", op):
            raise Unsupported(f"expected '{op}' but found '{self.peek()[1]}'")
        self.i += 1

    # ---- boolean level
    def parse_or(self):
        nodes = [self.parse_and()]
        while self.at_word("or"):
            self.next()
            nodes.append(self.parse_and())
        return nodes[0] if len(nodes) == 1 else ("or", nodes)

    def parse_and(self):
        nodes = [self.parse_not()]
        while self.at_word("and"):
            self.next()
            nodes.append(self.parse_not())
        return nodes[0] if len(nodes) == 1 else ("and", nodes)

    def parse_not(self):
        kind, val = self.peek()
        if kind == "group":
            gid = self.next()[1].strip("{} ").lower()
            negated = False
            if self.at_word("not"):
                self.next()
                negated = True
            self.expect_op("(")
            inner = self.parse_or()
            self.expect_op(")")
            if gid == "cash":
                return ("not", inner) if negated else inner
            if negated:
                self.ignored.append(gid)
                return ("true",)
            raise Unsupported(f"the stock group {{{gid}}} (its member list is not available here)")
        if self.at_word("not"):
            self.next()
            self.expect_op("(")
            inner = self.parse_or()
            self.expect_op(")")
            return ("not", inner)
        return self.parse_cmp()

    def parse_cmp(self):
        left = self.parse_arith()
        kind, val = self.peek()
        if kind == "op" and val in ("<", ">", "<=", ">=", "=", "==", "!="):
            self.next()
            return ("cmp", val, left, self.parse_arith())
        if kind == "word" and val in ("crosses", "crossed", "cross"):
            self.next()
            way = self.next()[1]
            if way not in ("above", "below"):
                raise Unsupported(f"'{val} {way}' (only 'crosses above' and 'crosses below' are supported)")
            return ("cross", way, left, self.parse_arith())
        return left

    # ---- arithmetic level
    def parse_arith(self):
        node = self.parse_term()
        while self.peek() in (("op", "+"), ("op", "-")):
            op = self.next()[1]
            node = ("bin", op, node, self.parse_term())
        return node

    def parse_term(self):
        node = self.parse_factor()
        while self.peek() in (("op", "*"), ("op", "/")):
            op = self.next()[1]
            node = ("bin", op, node, self.parse_factor())
        return node

    def parse_factor(self):
        kind, val = self.peek()
        if (kind, val) == ("op", "-"):
            self.next()
            return ("neg", self.parse_factor())
        if (kind, val) == ("op", "("):
            self.next()
            node = self.parse_or()
            self.expect_op(")")
            return node
        if kind == "num":
            k1, v1 = self.peek(1)
            if k1 == "word" and v1 in INTRADAY:
                raise Unsupported("intraday timeframes (minutes / hours)")
            if k1 == "word" and v1 in UNITS and self.peek(2) == ("word", "ago"):
                return self.parse_series()
            self.next()
            return ("num", float(val))
        return self.parse_series()

    # ---- a series term: [timeframe] [N days ago] field-or-function
    def parse_series(self):
        tf, off = None, None
        while True:
            kind, val = self.peek()
            if kind == "word" and val in TFS and tf is None:
                tf = val
                self.next()
                continue
            if kind == "word" and val == "latest" and off is None:
                off = (0, "candle")
                self.next()
                continue
            if kind == "num" and self.peek(1)[0] == "word" and self.peek(1)[1] in UNITS \
                    and self.peek(2) == ("word", "ago") and off is None:
                off = (int(float(val)), self.peek(1)[1])
                self.i += 3
                continue
            break
        if self.peek() == ("op", '"'):
            self.next()
            inner = self.parse_or()
            if self.peek() != ("op", '"'):
                raise Unsupported("a quoted expression is not closed")
            self.next()
            return ("scoped", tf, off, inner)
        kind, val = self.peek()
        if kind == "custom":
            self.next()
            m = re.match(r"\^(\d+)\((.*)\)\^$", val)
            return ("series", tf, off, "custom", (m.group(1), m.group(2)), [])
        if kind != "word":
            raise Unsupported(f"cannot read a value near '{val}'")
        if val in INTRADAY and val != "min":  # 'min' is also the minimum function; '5 min' is caught earlier
            raise Unsupported("intraday timeframes (minutes / hours)")
        for names in sorted(FUNCS, key=lambda n: -len(n)):
            if all(self.peek(j) == ("word", nm) for j, nm in enumerate(names)):
                self.i += len(names)
                return ("series", tf, off, "func", names, self.parse_args(names))
        if val in FIELDS:
            self.next()
            return ("series", tf, off, "field", (val,), [])
        if val in KNOWN_UNSUPPORTED:
            raise Unsupported(f"'{val}' is not supported yet")
        raise Unsupported(f"the word '{val}' is not recognised")

    def parse_args(self, names):
        spec = FUNCS[names]
        label = " ".join(names)
        self.expect_op("(")
        args = [self.parse_arith()]
        while self.peek() == ("op", ","):
            self.next()
            args.append(self.parse_arith())
        self.expect_op(")")
        if spec.endswith("+"):  # two or more values of the same kind
            if len(args) < 2:
                raise Unsupported(f"{label}( ) needs at least 2 values, the clause gives {len(args)}")
            return args
        if len(args) != len(spec):
            raise Unsupported(f"{label}( ) needs {len(spec)} value(s), the clause gives {len(args)}")
        for ch, a in zip(spec, args):
            if ch == "n" and a[0] != "num":
                raise Unsupported(f"{label}( ) expects a plain number here")
        return args


class Compiled:
    def __init__(self, ast, ignored, text):
        self.ast, self.ignored, self.text = ast, ignored, text


_CACHE = {}


def compile_clause(text):
    key = text.strip()
    if key in _CACHE:
        return _CACHE[key]
    p = _Parser(tokenize(key))
    ast = p.parse_or()
    if p.i != len(p.t):
        raise Unsupported(f"unexpected '{p.peek()[1]}' at the end of the clause")
    out = Compiled(ast, sorted(set(p.ignored)), key)
    _CACHE[key] = out
    return out


def custom_refs(compiled):
    """[(function id, parameters), ...] of the Chartink custom functions a clause uses."""
    found = []

    def walk(node):
        if isinstance(node, tuple) and len(node) >= 5 and node[0] == "series" and node[3] == "custom":
            if node[4] not in found:
                found.append(node[4])
        if isinstance(node, (tuple, list)):
            for child in node:
                walk(child)

    walk(compiled.ast)
    return found


def check_clause(text, customs=None, allow_missing=False):
    """(ok, message, ignored_groups). Never raises.
    customs = {function id: formula text}. allow_missing=True accepts a clause whose custom
    functions have no formula yet (the formula is entered on the next page)."""
    try:
        c = compile_clause(text)
    except Unsupported as e:
        return False, str(e), []
    except Exception as e:  # pragma: no cover
        return False, f"could not read the clause ({type(e).__name__})", []
    customs = customs or {}
    for cid, _params in custom_refs(c):
        formula = str(customs.get(cid, "") or "").strip()
        if not formula:
            if allow_missing:
                continue
            return False, f"it uses Chartink function {cid}, so its formula is needed", c.ignored
        try:
            compile_clause(formula)
        except Unsupported as e:
            return False, f"the formula for function {cid} cannot be read: {e}", c.ignored
    return True, "", c.ignored


# ------------------------------------------------------------------ indicators
def rsi_wilder(close, n=14):
    delta = close.diff()
    gain = delta.clip(lower=0).to_numpy()
    loss = (-delta.clip(upper=0)).to_numpy()
    size = len(close)
    ag = np.full(size, np.nan)
    al = np.full(size, np.nan)
    if size > n:
        xg, xl = gain[n:].copy(), loss[n:].copy()
        xg[0], xl[0] = gain[1:n + 1].mean(), loss[1:n + 1].mean()
        ag[n:] = pd.Series(xg).ewm(alpha=1.0 / n, adjust=False).mean().to_numpy()
        al[n:] = pd.Series(xl).ewm(alpha=1.0 / n, adjust=False).mean().to_numpy()
    rs = np.divide(ag, al, out=np.full(size, np.nan), where=al != 0)
    out = 100.0 - 100.0 / (1.0 + rs)
    out[(al == 0) & (ag > 0)] = 100.0
    return pd.Series(out, index=close.index)


def psar(high, low, close, af_start=0.02, af_step=0.02, af_max=0.25):
    h, l, c = high.to_numpy(), low.to_numpy(), close.to_numpy()
    n = len(h)
    sar = np.zeros(n)
    if n == 0:
        return pd.Series(sar, index=high.index)
    bull = bool(c[1] >= c[0]) if n > 1 else True
    af = af_start
    ep = h[0] if bull else l[0]
    sar[0] = l[0] if bull else h[0]
    for i in range(1, n):
        s = sar[i - 1] + af * (ep - sar[i - 1])
        if bull:
            s = min(s, l[i - 1], l[i - 2] if i > 1 else l[i - 1])
            if l[i] < s:
                bull, s, ep, af = False, ep, l[i], af_start
            elif h[i] > ep:
                ep, af = h[i], min(af + af_step, af_max)
        else:
            s = max(s, h[i - 1], h[i - 2] if i > 1 else h[i - 1])
            if h[i] > s:
                bull, s, ep, af = True, ep, h[i], af_start
            elif l[i] < ep:
                ep, af = l[i], min(af + af_step, af_max)
        sar[i] = s
    return pd.Series(sar, index=high.index)


def _true_range(frame):
    h, l, c = frame["high"], frame["low"], frame["close"]
    return pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)


def atr(frame, n):
    return _true_range(frame).ewm(alpha=1 / n, adjust=False).mean()


def adx(frame, n):
    h, l = frame["high"], frame["low"]
    up, dn = h.diff(), -l.diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=frame.index)
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=frame.index)
    a = atr(frame, n)
    pdi = 100 * plus.ewm(alpha=1 / n, adjust=False).mean() / a
    mdi = 100 * minus.ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean()


def ema(s, n):
    # seeded with the simple average of the first n values, like most charting packages
    out = np.full(len(s), np.nan)
    v = s.to_numpy(dtype=float)
    if len(v) >= n:
        k = 2.0 / (n + 1)
        out[n - 1] = np.nanmean(v[:n])
        for i in range(n, len(v)):
            out[i] = v[i] * k + out[i - 1] * (1 - k)
    return pd.Series(out, index=s.index)


def macd_parts(close, a, b, sig):
    # Chartink writes macd line( 26 , 12 , 9 ): slow, fast, signal. The smaller of the first two
    # numbers is taken as the fast one, so either order gives the same answer.
    fast, slow = int(min(a, b)), int(max(a, b))
    line = ema(close, fast) - ema(close, slow)
    signal = pd.Series(np.nan, index=close.index)
    valid = line.dropna()
    if len(valid) >= int(sig):
        signal.loc[valid.index] = ema(valid, int(sig)).to_numpy()
    return line, signal, line - signal


def bollinger(close, n, k):
    mid = close.rolling(int(n), min_periods=int(n)).mean()
    sd = close.rolling(int(n), min_periods=int(n)).std(ddof=0)  # population deviation, as most platforms
    return mid, mid + k * sd, mid - k * sd


def wma(s, n):
    w = np.arange(1, n + 1, dtype=float)
    return s.rolling(n, min_periods=n).apply(lambda x: float(np.dot(x, w) / w.sum()), raw=True)


# ------------------------------------------------------------------ evaluation
class _Frames:
    def __init__(self, df):
        d = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        d.columns = ["open", "high", "low", "close", "volume"]
        self.daily = d
        self.index = df.index
        days = df.index.values.astype("datetime64[D]").astype("int64")
        months = df.index.year * 12 + df.index.month
        self.codes = {"weekly": (days + 3) // 7, "monthly": np.asarray(months)}
        self._frames = {"daily": d}
        self.default_tf = None  # timeframe of the quoted expression being evaluated
        self.cache = {}
        self.customs = {}  # custom function id -> compiled formula

    def frame(self, tf):
        if tf not in self._frames:
            g = self.daily.groupby(self.codes[tf], sort=True)
            self._frames[tf] = pd.DataFrame(
                {"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                 "close": g["close"].last(), "volume": g["volume"].sum()}
            )
        return self._frames[tf]

    def to_daily(self, s, tf):
        if tf == "daily":
            return s
        return pd.Series(s.reindex(self.codes[tf]).to_numpy(), index=self.index)


def _as_bool_series(v, index):
    if isinstance(v, pd.Series):
        return v.fillna(False).astype(bool)
    return pd.Series(bool(v), index=index)


def _ev(node, fr, tf):
    kind = node[0]
    if kind == "num":
        return node[1]
    if kind == "true":
        return True
    if kind == "neg":
        return -_ev(node[1], fr, tf)
    if kind == "bin":
        a, b = _ev(node[2], fr, tf), _ev(node[3], fr, tf)
        op = node[1]
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        with np.errstate(divide="ignore", invalid="ignore"):
            return a / b
    if kind == "cmp":
        a, b = _ev(node[2], fr, tf), _ev(node[3], fr, tf)
        op = node[1]
        res = {"<": lambda: a < b, ">": lambda: a > b, "<=": lambda: a <= b, ">=": lambda: a >= b,
               "=": lambda: a == b, "==": lambda: a == b, "!=": lambda: a != b}[op]()
        return _as_bool_series(res, fr.index)
    if kind == "cross":
        a, b = _ev(node[2], fr, tf), _ev(node[3], fr, tf)
        a = a if isinstance(a, pd.Series) else pd.Series(float(a), index=fr.index)
        b = b if isinstance(b, pd.Series) else pd.Series(float(b), index=fr.index)
        if node[1] == "above":
            res = (a > b) & (a.shift(1) <= b.shift(1))
        else:
            res = (a < b) & (a.shift(1) >= b.shift(1))
        return _as_bool_series(res, fr.index)
    if kind in ("and", "or"):
        parts = [_as_bool_series(_ev(n, fr, tf), fr.index) for n in node[1]]
        out = parts[0]
        for p in parts[1:]:
            out = (out & p) if kind == "and" else (out | p)
        return out
    if kind == "not":
        return ~_as_bool_series(_ev(node[1], fr, tf), fr.index)
    if kind == "series":
        return _ev_series(node, fr, tf)
    if kind == "scoped":
        if tf is not None:
            raise Unsupported("a quoted expression inside an indicator")
        _, tfp, off, inner = node
        before = fr.default_tf
        fr.default_tf = tfp or before
        try:
            res = _ev(inner, fr, None)
            scope_tf = fr.default_tf or "daily"
        finally:
            fr.default_tf = before
        if off is not None and off[0]:
            n, unit = off
            if scope_tf != "daily" or unit not in ("day", "days", "candle", "candles"):
                raise Unsupported(f"'{n} {unit} ago' in front of a {scope_tf} quoted expression")
            if isinstance(res, pd.Series):
                res = res.shift(n, fill_value=False) if res.dtype == bool else res.shift(n)
        return res
    raise Unsupported(f"internal: unknown node {kind}")


def _compute(kind, names, args, frame, fr, use_tf):
    if kind == "field":
        return frame[names[0]]
    spec = FUNCS[names]
    vals = []
    if spec.endswith("+"):
        vals = [_ev(a, fr, use_tf) for a in args]
    else:
        for ch, a in zip(spec, args):
            vals.append(a[1] if ch == "n" else _ev(a, fr, use_tf))
    name = names[0]
    if name in ("abs", "least", "greatest"):
        ser = [v if isinstance(v, pd.Series) else pd.Series(float(v), index=frame.index) for v in vals]
        if name == "abs":
            return ser[0].abs()
        both = pd.concat(ser, axis=1)
        return both.min(axis=1, skipna=False) if name == "least" else both.max(axis=1, skipna=False)
    key = (names, tuple(vals), use_tf) if set(spec) == {"n"} else None  # indicators of the price itself
    if key is not None and key in fr.cache:
        return fr.cache[key]
    out = _compute_indicator(name, names, vals, frame)
    if key is not None:
        fr.cache[key] = out
    return out


def _compute_indicator(name, names, vals, frame):
    if name in ("max", "min"):
        n, s = int(vals[0]), vals[1]
        s = s if isinstance(s, pd.Series) else pd.Series(float(s), index=frame.index)
        r = s.rolling(n, min_periods=n)
        return r.max() if name == "max" else r.min()
    if name in ("sma", "ema", "wma"):
        s, n = vals[0], int(vals[1])
        s = s if isinstance(s, pd.Series) else pd.Series(float(s), index=frame.index)
        if name == "sma":
            return s.rolling(n, min_periods=n).mean()
        return ema(s, n) if name == "ema" else wma(s, n)
    if name == "rsi":
        return rsi_wilder(frame["close"], int(vals[0]))
    if name == "atr":
        return atr(frame, int(vals[0]))
    if name == "adx":
        return adx(frame, int(vals[0]))
    if name == "parabolic":
        return psar(frame["high"], frame["low"], frame["close"], vals[0], vals[1], vals[2])
    if name == "macd":
        line, signal, hist = macd_parts(frame["close"], vals[0], vals[1], vals[2])
        return {"line": line, "signal": signal, "histogram": hist}[names[1]]
    if names[1:] == ("bollinger", "band"):
        mid, up, low = bollinger(frame["close"], vals[0], vals[1])
        return {"upper": up, "middle": mid, "lower": low}[name]
    raise Unsupported(f"'{' '.join(names)}' is not supported yet")


def _ev_series(node, fr, tf):
    _, tfp, off, kind, names, args = node
    if kind == "custom":
        cid = names[0]
        if tf is not None:
            raise Unsupported(f"custom function {cid} inside an indicator")
        formula = fr.customs.get(cid)
        if formula is None:
            raise Unsupported(f"custom function {cid} needs its formula")
        return _ev(("scoped", tfp, off, formula.ast), fr, None)
    if tf is not None and tfp not in (None, tf):
        raise Unsupported("two different timeframes inside one indicator")
    use_tf = tfp or tf or fr.default_tf or "daily"
    frame = fr.frame(use_tf)
    s = _compute(kind, names, args, frame, fr, use_tf)
    day_shift = 0
    if off is not None:
        n, unit = off
        in_tf = (unit in ("candle", "candles")
                 or (use_tf == "daily" and unit in ("day", "days"))
                 or (use_tf == "weekly" and unit in ("week", "weeks"))
                 or (use_tf == "monthly" and unit in ("month", "months")))
        if in_tf:
            s = s.shift(n)
        elif unit in ("day", "days") and tf is None:
            day_shift = n
        else:
            raise Unsupported(f"'{n} {unit} ago' on a {use_tf} value")
    if tf is not None:
        return s
    daily = fr.to_daily(s, use_tf)
    return daily.shift(day_shift) if day_shift else daily


def signals(compiled, df, customs=None):
    """True/False for every row of df (columns Open High Low Close Volume, sorted by date)."""
    fr = _Frames(df)
    fr.customs = {str(k): compile_clause(v) for k, v in (customs or {}).items() if str(v).strip()}
    val = _ev(compiled.ast, fr, None)
    if isinstance(val, pd.Series) and val.dtype != bool:
        raise Unsupported("the clause is not a yes/no condition")
    return _as_bool_series(val, df.index)


def supported_text():
    return (
        "Supported: daily/weekly/monthly close, open, high, low, volume; 'N days ago'; "
        "max, min, sma, ema, wma, rsi, atr, adx, parabolic sar, macd line/signal/histogram, "
        "upper/middle/lower bollinger band, abs, least, greatest; + - * /; comparisons; crosses above/below; "
        "and, or, not( ); quoted expressions; Chartink custom functions (you enter the formula)."
    )
