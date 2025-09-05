# diagnostics.py
from __future__ import annotations
import numpy as np
import pandas as pd

def _to_monthly_last(prices_daily: pd.DataFrame) -> pd.DataFrame:
    # month-end prices (use 'ME' to avoid deprecation)
    return prices_daily.resample("ME").last()

def _monthly_returns(prices_daily: pd.DataFrame) -> pd.DataFrame:
    pxm = _to_monthly_last(prices_daily)
    return pxm.pct_change()

def _bucket_labels(scores_row: pd.Series, n: int) -> pd.Series:
    """
    Cross-sectional bucket labels 1..n (1 = worst, n = best) for one date's scores.
    We rank ignoring NaNs, then map ranks to quantile buckets.
    """
    x = scores_row.copy()
    valid = x.dropna()
    if valid.empty:
        return pd.Series(index=x.index, dtype="float64")  # all NaN
    # rank 1..K (higher score = better rank)
    ranks = valid.rank(method="first", ascending=True)
    K = float(len(valid))
    # percentile in (0,1]; map to 1..n
    pct = ranks / (K + 1e-12)
    b = np.floor(pct * n).astype(int) + 1
    b = b.clip(1, n)
    out = pd.Series(index=x.index, dtype="float64")
    out.loc[valid.index] = b.values
    return out

def _decile_table(scores: pd.DataFrame, n: int) -> pd.DataFrame:
    """
    For each month (row), assign each ticker (col) to bucket 1..n based on that row's score.
    Returns a DataFrame of the same shape with integers (or NaN when score NaN).
    """
    n = int(n)
    return scores.apply(lambda row: _bucket_labels(row, n), axis=1)

def _series_stats(ret: pd.Series) -> dict:
    ret = pd.Series(ret).dropna()
    out = {"N": len(ret)}
    if out["N"] == 0:
        return {**out, "Mean_m": np.nan, "AnnRet": np.nan, "AnnVol": np.nan, "Sharpe": np.nan, "tstat": np.nan, "MaxDD": np.nan}
    m = ret.mean()
    s = ret.std(ddof=0)
    ann_ret = m * 12.0
    ann_vol = s * np.sqrt(12.0)
    sharpe = (ann_ret / ann_vol) if ann_vol > 0 else np.nan
    # t-stat of mean (monthly)
    tstat = (m / (ret.std(ddof=1)/np.sqrt(len(ret)))) if len(ret) > 1 and ret.std(ddof=1) > 0 else np.nan
    # drawdown
    eq = (1.0 + ret).cumprod()
    peak = eq.cummax()
    dd = (eq/peak - 1.0).min() if len(eq) else np.nan
    return {"N": out["N"], "Mean_m": m, "AnnRet": ann_ret, "AnnVol": ann_vol, "Sharpe": sharpe, "tstat": tstat, "MaxDD": dd}

def run_factor_diagnostics(prices_daily: pd.DataFrame, scores: pd.DataFrame, deciles: int = 10, out_prefix: str | None = None) -> dict:
    """
    Build decile buckets each month from `scores` (row = month-end, col = ticker),
    realize returns in the *next* month using prices, and compute:
      - bucket return series (Q1..Qn)
      - factor long-short series (Qn - Q1)
      - simple turnover estimates (fraction of names that changed each month per bucket)
    Saves CSVs if `out_prefix` is provided.
    Returns a dict with DataFrames/Series.
    """
    # Monthly returns aligned to month-end index
    mret = _monthly_returns(prices_daily)
    # Ensure scores are month-end index too
    scores = scores.copy()
    scores.index = pd.to_datetime(scores.index)
    scores.index = scores.index.to_period("M").to_timestamp("M")

    # Build bucket labels per month
    lab = _decile_table(scores, deciles).astype("float")

    # Compute bucket returns at next month
    months = sorted(lab.index)
    bucket_cols = [f"Q{i}" for i in range(1, deciles+1)]
    bucket_ret = pd.DataFrame(index=months[1:], columns=bucket_cols, dtype="float64")
    ls = pd.Series(index=months[1:], dtype="float64")

    # Simple turnover: 1 - overlap fraction vs previous month (per bucket)
    bucket_turn = pd.DataFrame(index=months[1:], columns=bucket_cols, dtype="float64")

    for i in range(len(months)-1):
        t = months[i]
        t1 = months[i+1]

        labels_t = lab.loc[t]
        for q in range(1, deciles+1):
            members_t = labels_t[labels_t == q].index
            if len(members_t) == 0 or t1 not in mret.index:
                bucket_ret.loc[t1, f"Q{q}"] = np.nan
                bucket_turn.loc[t1, f"Q{q}"] = np.nan
                continue
            r = mret.loc[t1, members_t].dropna()
            bucket_ret.loc[t1, f"Q{q}"] = r.mean() if len(r) else np.nan

            # turnover vs previous month membership
            if i == 0:
                bucket_turn.loc[t1, f"Q{q}"] = np.nan
            else:
                labels_tm1 = lab.loc[months[i-1]]
                members_tm1 = set(labels_tm1[labels_tm1 == q].dropna().index)
                members_t_set = set(members_t)
                overlap = len(members_tm1 & members_t_set)
                denom = len(members_t_set) if len(members_t_set) else np.nan
                bucket_turn.loc[t1, f"Q{q}"] = 1.0 - (overlap / denom) if denom else np.nan

        # factor long-short = top decile - bottom decile
        top = bucket_ret.loc[t1, f"Q{deciles}"]
        bot = bucket_ret.loc[t1, "Q1"]
        ls.loc[t1] = (top - bot) if pd.notna(top) and pd.notna(bot) else np.nan

    # Summaries
    stats_ls = _series_stats(ls)
    stats_buckets = {c: _series_stats(bucket_ret[c].dropna()) for c in bucket_cols}

    # Save CSVs
    if out_prefix:
        bucket_ret.to_csv(f"{out_prefix}.bucket_returns.csv", index_label="month")
        ls.to_csv(f"{out_prefix}.factor_ls.csv", index_label="month", header=["ls"])
        bucket_turn.to_csv(f"{out_prefix}.bucket_turnover.csv", index_label="month")

    # Print concise summary
    print("Factor (Q{0}-Q1) summary:".format(deciles))
    print(f"  N months: {stats_ls['N']}")
    print(f"  AnnRet:   {stats_ls['AnnRet']:.2%}  AnnVol: {stats_ls['AnnVol']:.2%}  Sharpe: {stats_ls['Sharpe']:.2f}")
    print(f"  t-stat:   {stats_ls['tstat']:.2f}  MaxDD:  {stats_ls['MaxDD']:.2%}")
    if out_prefix:
        print(f"  saved: {out_prefix}.bucket_returns.csv, {out_prefix}.factor_ls.csv, {out_prefix}.bucket_turnover.csv")

    return {
        "bucket_returns": bucket_ret,
        "factor_ls": ls,
        "bucket_turnover": bucket_turn,
        "stats_ls": stats_ls,
        "stats_buckets": stats_buckets,
    }
