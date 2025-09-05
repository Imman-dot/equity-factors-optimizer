import numpy as np, pandas as pd
try:
    import cvxpy as cp
except Exception:
    cp = None

def to_monthly_last(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.resample("ME").last()

def monthly_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return to_monthly_last(prices).pct_change()

def expected_mu_from_scores(scores: pd.DataFrame, month, mu_scale_ann: float = 0.12) -> pd.Series:
    m = pd.to_datetime(month).to_period("M").to_timestamp("M")
    s = scores.loc[m].dropna()
    if s.empty: return pd.Series(dtype=float)
    z = (s - s.mean()) / (s.std(ddof=0) + 1e-12)
    mu_m = (mu_scale_ann / 12.0) * z
    return mu_m.sort_index()

def covariance_from_prices(prices_daily: pd.DataFrame, month, lookback: int = 36,
                           shrink: float = 0.2, tickers: list[str] | None = None) -> pd.DataFrame:
    mret = monthly_returns(prices_daily)
    m = pd.to_datetime(month).to_period("M").to_timestamp("M")
    if m not in mret.index:
        raise ValueError("Month not in returns index.")
    end_idx = mret.index.get_loc(m)
    start_idx = max(0, end_idx - lookback)
    win = mret.iloc[start_idx:end_idx]
    if tickers is not None:
        tickers = [t for t in tickers if t in win.columns]
        win = win.loc[:, tickers]
    win = win.dropna(how="all").dropna(axis=1, how="all")
    cov = win.cov(ddof=0)
    if cov.empty:
        raise ValueError("Empty covariance after dropna; try fewer NaNs or fewer tickers.")
    D = np.diag(np.diag(cov.values))
    Sig = (1 - shrink) * cov.values + shrink * D
    return pd.DataFrame(Sig, index=cov.index, columns=cov.columns)

def optimize_mean_variance(mu: pd.Series, Sigma: pd.DataFrame, risk_aversion: float = 5.0,
                           max_weight: float = 0.15, long_only: bool = True,
                           w_prev: pd.Series | None = None, stab: float = 0.0) -> pd.Series:
    tickers = list(mu.index.intersection(Sigma.index))
    mu = mu.loc[tickers]
    Sigma = Sigma.loc[tickers, tickers]
    n = len(tickers)
    if n == 0:
        return pd.Series(dtype=float)
    if cp is None:
        # fallback heuristic if cvxpy not available
        w = np.maximum(mu.values, 0.0) if long_only else mu.values
        if np.allclose(w, 0): w = np.ones(n)
        w = np.clip(w, 0, max_weight) if max_weight is not None else w
        w = w / (w.sum() if w.sum() != 0 else n)
        return pd.Series(w, index=tickers)
    w = cp.Variable(n)
    gamma = float(risk_aversion)
    obj = mu.values @ w - gamma * cp.quad_form(w, Sigma.values)
    if w_prev is not None and float(stab) > 0:
        prev = np.array([float(w_prev.get(t, 0.0)) for t in tickers])
        obj -= float(stab) * cp.sum_squares(w - prev)
    cons = [cp.sum(w) == 1]
    if long_only: cons += [w >= 0]
    if max_weight is not None: cons += [w <= max_weight]
    prob = cp.Problem(cp.Maximize(obj), cons)
    try:
        prob.solve(solver=cp.OSQP, verbose=False)
    except Exception:
        prob.solve(verbose=False)
    wv = w.value
    if wv is None:
        wv = np.ones(n) / n
    wv = np.clip(wv, 0 if long_only else -1, max_weight if max_weight is not None else 1)
    wv = wv / (wv.sum() if wv.sum() != 0 else n)
    return pd.Series(wv, index=tickers)
