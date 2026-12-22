"""Shared by the Live Scanner (lipun.py) and the Historical Signals page.

Nothing here is stored on the server. Each visitor's strategy list and clauses live in that
visitor's own browser session (st.session_state), so nobody sees anybody else's strategies.
To keep a list between visits, the visitor downloads it as a small JSON file and loads it again.
"""
import html
import json
import re

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE = "https://chartink.com"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}
COLS = ["Run", "Name", "Link or clause"]


# ----------------------------------------------------------------- Chartink
def _csrf(soup):
    tag = soup.find("meta", {"name": "csrf-token"})
    if not tag:
        raise RuntimeError("Could not find Chartink CSRF token (site layout may have changed).")
    return tag["content"]


def _balanced_from(text, start):
    """Return text from `start` up to the matching closing parenthesis."""
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def extract_clause(page_html):
    """Find the scan clause inside a Chartink screener page, whatever tag/attribute holds it."""
    soup = BeautifulSoup(page_html, "html.parser")

    # 1) attribute literally named scan_clause (plain, vue ':' form, or dashed)
    for el in soup.find_all(True):
        for key in ("scan_clause", ":scan_clause", "scan-clause", ":scan-clause"):
            if el.has_attr(key) and el[key]:
                val = el[key]
                val = val if isinstance(val, str) else " ".join(val)
                val = html.unescape(val).strip().strip("'\"")
                if "{" in val:
                    return val

    # 2) structure-based: look for "( {cash} (" style openings and take everything up to the
    #    matching closing bracket. Works for attributes, inline JSON and JS strings alike.
    txt = html.unescape(page_html)
    txt = (txt.replace("\\u0022", '"').replace("\\u0027", "'")
              .replace("\\u003C", "<").replace("\\u003E", ">")
              .replace("\\/", "/").replace('\\"', '"'))
    cands = []
    for m in re.finditer(r"\(\s*\{[^{}]{1,40}\}\s*\(", txt):
        c = _balanced_from(txt, m.start())
        if c and len(c) > 20:
            cands.append(c.strip())
    if cands:
        return max(cands, key=len)
    raise ValueError("clause not found in page")


def fetch_clause(link):
    """Read the scan clause from a Chartink screener link (no scan is run)."""
    r = requests.get(link.strip(), headers=HEADERS, timeout=25)
    r.raise_for_status()
    try:
        return extract_clause(r.text)
    except ValueError:
        blocked = any(k in r.text for k in ("Just a moment", "cf-chl", "Attention Required"))
        raise RuntimeError(
            f"Could not find the scan clause on that page (HTTP {r.status_code}, {len(r.text)} chars"
            f"{', Cloudflare check page received' if blocked else ''}). Paste the clause instead."
        )


def fetch_chartink(link="", clause=""):
    """Run a scan on Chartink. Returns (table, clause_used)."""
    s = requests.Session()
    s.headers.update(HEADERS)
    page_url = link.strip() if link.strip() else f"{BASE}/screener"
    r = s.get(page_url, timeout=25)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")

    if link.strip():
        try:
            clause = extract_clause(r.text)
        except ValueError:
            blocked = any(k in r.text for k in ("Just a moment", "cf-chl", "Attention Required"))
            raise RuntimeError(
                f"Could not find the scan clause on that page (HTTP {r.status_code}, "
                f"{len(r.text)} chars, {r.text.lower().count('clause')} mentions of 'clause'"
                f"{', Cloudflare check page received' if blocked else ''}). "
                "Use the 'Scan clause' tab instead - see the how-to on that tab."
            )
    clause = clause.strip()
    if not clause:
        raise RuntimeError("Empty scan clause.")

    token = _csrf(soup)
    resp = s.post(
        f"{BASE}/screener/process",
        data={"scan_clause": clause, "debug_clause": ""},
        headers={"X-CSRF-TOKEN": token, "X-Requested-With": "XMLHttpRequest",
                 "Referer": page_url, "Origin": BASE},
        timeout=40,
    )
    resp.raise_for_status()
    payload = resp.json()
    if "data" not in payload:
        raise RuntimeError(f"Chartink returned: {str(payload)[:300]}")

    df = pd.DataFrame(payload["data"])
    if df.empty:
        return df, clause
    df = df.rename(columns={"nsecode": "Symbol", "name": "Name", "per_chg": "% Chg",
                            "close": "Close", "volume": "Volume", "bsecode": "BSE"})
    keep = [c for c in ["Symbol", "Name", "% Chg", "Close", "Volume"] if c in df.columns]
    return df[keep].reset_index(drop=True), clause


# ------------------------------------------------------------ strategy list
def empty_strats():
    """What every new visitor starts with: one blank row."""
    return pd.DataFrame([{"Run": True, "Name": "", "Link or clause": ""}])


def strats_to_json(df, customs=None):
    """The strategy table as JSON text, for the visitor to download and keep.
    Chartink custom-function formulas (if any) are saved with it."""
    clean = df.reindex(columns=COLS).copy()
    clean["Run"] = clean["Run"].fillna(True).astype(bool)
    records = clean.fillna("").to_dict("records")
    customs = {str(k): str(v) for k, v in (customs or {}).items() if str(v).strip()}
    if customs:
        return json.dumps({"strategies": records, "customs": customs}, indent=2, ensure_ascii=False)
    return json.dumps(records, indent=2, ensure_ascii=False)


def customs_from_json(text):
    """The custom-function formulas stored in a downloaded list (empty if there are none)."""
    try:
        data = json.loads(text)
    except Exception:
        return {}
    if isinstance(data, dict) and isinstance(data.get("customs"), dict):
        return {str(k): str(v) for k, v in data["customs"].items()}
    return {}


def strats_from_json(text):
    """Read a downloaded list back. Raises ValueError if the file is not a strategy list."""
    try:
        data = json.loads(text)
    except Exception:
        raise ValueError("this file is not valid JSON")
    if isinstance(data, dict) and "strategies" in data:
        data = data["strategies"]
    if not isinstance(data, list) or not all(isinstance(r, dict) for r in data):
        raise ValueError("expected a list of strategies")
    df = pd.DataFrame(data)
    for c in COLS:
        if c not in df.columns:
            df[c] = True if c == "Run" else ""
    df["Run"] = df["Run"].fillna(True).astype(bool)
    df[["Name", "Link or clause"]] = df[["Name", "Link or clause"]].fillna("").astype(str)
    return df[COLS].reset_index(drop=True) if len(df) else empty_strats()


def named_rows(df):
    """Strategies that have a link or clause, with the same names both pages use.
    Blank names become 'Strategy N' (N = row number), repeated names get ' (2)', ' (3)'."""
    out, seen = [], {}
    for i, (_, r) in enumerate(df.iterrows()):
        value = str(r.get("Link or clause", "") or "").strip()
        name = str(r.get("Name", "") or "").strip() or f"Strategy {i + 1}"
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:
            name = f"{name} ({seen[name]})"
        if value:
            run = r.get("Run", True)
            out.append({"name": name, "value": value, "run": True if pd.isna(run) else bool(run)})
    return out


# ------------------------------------------------------------- clause store
# `store` is a plain dict that lives in the visitor's session (st.session_state["clauses"]).
def remember_clause(store, value, clause):
    """Remember which clause a link / clause cell stands for, so page 2 needs no network."""
    value, clause = str(value).strip(), str(clause).strip()
    if value and clause:
        store[value] = clause


def clause_for(store, value, allow_fetch=True):
    """The scan clause behind a strategy cell. Returns (clause or None, note)."""
    value = str(value).strip()
    if not value.lower().startswith("http"):
        return value, ""  # the cell already holds the clause
    if store.get(value):
        return store[value], ""
    if not allow_fetch:
        return None, "Run this strategy once on the Live Scanner page so its clause is read from the link."
    try:
        clause = fetch_clause(value)
    except Exception as e:
        return None, f"Could not read the clause from the link: {e}"
    remember_clause(store, value, clause)
    return clause, ""
