from __future__ import annotations
import numpy as np, pandas as pd
from optimize import expected_mu_from_scores, covariance_from_prices, optimize_mean_variance

def _to_monthly_last(px: pd.DataFrame) -> pd.DataFrame:
    return px.resample("ME").last()

def _monthly_returns(px: pd.DataFrame) -> pd.DataFrame:
    return _to_monthly_last(px).pct_change()

def run_opt_backtest(
    prices_daily: pd.DataFrame,
    scores: pd.DataFrame,
    long_only: bool = True,
    top_k: int = 15,
    mu_scale_ann: float = 0.12,
    lookback: int = 36,
    shrink: float = 0.20,
    risk_aversion: float = 5.0,
    max_weight: float = 0.15,
    tc_bps: float = 5.0,
    stab: float = 0.0,
) -> dict:
    mret = _monthly_returns(prices_daily)
    scores = scores.copy()
    scores.index = pd.to_datetime(scores.index).to_period("M").to_timestamp("M")
    months = sorted(set(mret.index).intersection(scores.index))
    if len(months) < 3:
        raise ValueError("Not enough months to run optimized backtest.")
    rows = []; prev_w = None; eq = 1.0
    cost_rate = float(tc_bps) / 10_000.0
    for i in range(len(months) - 1):
        m, m_next = months[i], months[i + 1]
        srow = scores.loc[m].dropna()
        cand = srow.sort_values(ascending=False).head(top_k).index if (top_k > 0 and len(srow) > top_k) else srow.index
        mu = expected_mu_from_scores(scores, m, mu_scale_ann).reindex(cand).dropna()
        Sigma = covariance_from_prices(prices_daily, m, lookback=lookback, shrink=shrink, tickers=list(cand))
        w = optimize_mean_variance(mu, Sigma, risk_aversion=risk_aversion, max_weight=max_weight,
                                   long_only=long_only, w_prev=prev_w, stab=stab)
        if prev_w is None: turnover = float(np.abs(w).sum())
        else:
            prev_w = prev_w.reindex(w.index).fillna(0.0)
            turnover = float(np.abs(w - prev_w).sum())
        r_next = mret.loc[m_next, w.index].fillna(0.0)
        port_ret = float((w * r_next).sum()) - cost_rate * turnover
        eq *= (1.0 + port_ret)
        rows.append(dict(month=m_next, port_ret=port_ret, equity=eq, turnover=turnover))
        prev_w = w
    bt = pd.DataFrame(rows).set_index("month")
    rr = bt["port_ret"].dropna()
    if len(rr) == 0:
        stats = {"CAGR": float("nan"), "VolAnn": float("nan"), "Sharpe": float("nan"), "MaxDD": float("nan")}
    else:
        eqc = (1 + rr).cumprod()
        cagr = eqc.iloc[-1] ** (12 / len(rr)) - 1
        vol = rr.std(ddof=0) * np.sqrt(12)
        sharpe = cagr / vol if vol > 0 else float("nan")
        peak = eqc.cummax()
        mdd = float((eqc / peak - 1).min())
        stats = {"CAGR": cagr, "VolAnn": vol, "Sharpe": sharpe, "MaxDD": mdd}
    return {"bt": bt, "stats": stats}
