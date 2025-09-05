import pandas as pd
import numpy as np

# ---------- helpers ----------
def _to_me(ts):
    return pd.to_datetime(ts).to_period("M").to_timestamp("M")

def _full_month_index(idx):
    i = pd.Index(idx).sort_values()
    return pd.period_range(i.min(), i.max(), freq="M").to_timestamp("M")

def _winsorize_z(x: pd.Series, p: float = 0.02) -> pd.Series:
    x = x.astype(float)
    lo, hi = x.quantile(p), x.quantile(1 - p)
    x = x.clip(lo, hi)
    denom = x.std(ddof=0)
    if not np.isfinite(denom) or denom == 0:
        return x * 0.0
    return (x - x.mean()) / denom

def _panel_from_tidy(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Pivot a tidy fundamentals column to monthly panel and forward-fill per ticker."""
    if col not in df.columns:
        raise KeyError(col)
    p = df.pivot(index="date", columns="ticker", values=col).sort_index()
    full = _full_month_index(p.index)
    p = p.reindex(full)
    p = p.groupby(axis=1, level=0).ffill()  # ffill down the rows for each ticker
    p.index.name, p.columns.name = "Date", "Ticker"
    return p

# ---------- public API ----------
def load_fundamentals_csv(path: str) -> pd.DataFrame:
    """
    Expected CSV schema (wide-or-tidy both ok, we use tidy):
      required: date, ticker
      optional value cols: pe, pb, ps, fcf_yield, ev_ebitda
      optional quality cols: roe, gross_margin, leverage, accruals
    Notes:
      - date can be YYYY-MM or YYYY-MM-DD; we map to calendar month-end.
      - ticker is uppercased, '.' -> '-' to match Yahoo symbols.
    """
    df = pd.read_csv(path)
    if "date" not in df.columns or "ticker" not in df.columns:
        raise ValueError("fundamentals CSV must include at least: date,ticker")

    df = df.copy()
    df["date"] = df["date"].apply(_to_me)
    df["ticker"] = (
        df["ticker"].astype(str).str.upper().str.replace(".", "-", regex=False)
    )
    # Make all metric columns numeric
    for c in df.columns:
        if c not in ("date", "ticker"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def compute_value_scores(fund: pd.DataFrame) -> pd.DataFrame:
    """
    Combine several value metrics into a single cross-sectional z-score per month:
      - Lower is better: PE, PB, PS, EV_EBITDA  -> use -z()
      - Higher is better: FCF_YIELD            -> use +z()
    Uses available columns; missing metrics are ignored.
    """
    cols_plus  = [c for c in ("fcf_yield",) if c in fund.columns]
    cols_minus = [c for c in ("pe", "pb", "ps", "ev_ebitda") if c in fund.columns]
    if not cols_plus and not cols_minus:
        raise ValueError("No value metrics found (expected one of pe,pb,ps,ev_ebitda,fcf_yield).")

    panels = []
    for c in cols_plus:
        p = _panel_from_tidy(fund, c)
        z = p.apply(_winsorize_z, axis=1)
        panels.append(z)
    for c in cols_minus:
        p = _panel_from_tidy(fund, c)
        z = p.apply(_winsorize_z, axis=1)
        panels.append(-z)  # lower is better -> negate

    score = sum(panels) / len(panels)
    score.index.name, score.columns.name = "Date", "Ticker"
    return score

def compute_quality_scores(fund: pd.DataFrame) -> pd.DataFrame:
    """
    Combine quality metrics:
      - Higher better: ROE, GROSS_MARGIN
      - Lower better: LEVERAGE, ACCRUALS
    """
    plus  = [c for c in ("roe", "gross_margin") if c in fund.columns]
    minus = [c for c in ("leverage", "accruals") if c in fund.columns]
    if not plus and not minus:
        raise ValueError("No quality metrics found (expected one of roe,gross_margin,leverage,accruals).")

    panels = []
    for c in plus:
        p = _panel_from_tidy(fund, c)
        z = p.apply(_winsorize_z, axis=1)
        panels.append(z)
    for c in minus:
        p = _panel_from_tidy(fund, c)
        z = p.apply(_winsorize_z, axis=1)
        panels.append(-z)

    score = sum(panels) / len(panels)
    score.index.name, score.columns.name = "Date", "Ticker"
    return score

def blend_scores(pieces: dict[str, pd.DataFrame], weights: dict[str, float]) -> pd.DataFrame:
    """Weighted sum of provided score tables; auto-align on Date x Ticker."""
    out = None
    for k, w in weights.items():
        if k not in pieces or pieces[k] is None:
            continue
        df = pieces[k]
        out = df.mul(w) if out is None else out.add(df.mul(w), fill_value=0.0)
    if out is None:
        raise ValueError("blend_scores: nothing to blend.")
    out.index.name, out.columns.name = "Date", "Ticker"
    return out
