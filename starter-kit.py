#!/usr/bin/env python3
import argparse
from datetime import datetime, date

import numpy as np
import pandas as pd
import yfinance as yf

from optimize import to_monthly_last, monthly_returns
from factors import (
    load_fundamentals_csv,
    compute_value_scores,
    compute_quality_scores,
    blend_scores,
)
from opt_backtest import run_opt_backtest
from optimize import (
    expected_mu_from_scores,
    covariance_from_prices,
    optimize_mean_variance,
)

# ----------------------------
# Helpers
# ----------------------------
def parse_date(s: str) -> date:
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"Date '{s}' is not YYYY-MM-DD (e.g., 2019-01-31)."
        )

def parse_universe_str(s: str) -> list[str]:
    out, seen = [], set()
    for chunk in s.split(","):
        sym = chunk.strip().upper().replace(".", "-")
        if sym and sym not in seen:
            seen.add(sym)
            out.append(sym)
    return out

def fetch_adj_close(tickers: list[str], start: date, end: date) -> pd.DataFrame:
    """
    Download adjusted close prices from Yahoo Finance and normalize to:
    index=Date, columns=Tickers.
    """
    start_str, end_str = start.isoformat(), end.isoformat()
    raw = yf.download(tickers, start=start_str, end=end_str, auto_adjust=True, progress=False)
    if raw.empty:
        raise RuntimeError("yfinance returned no data — check tickers or dates.")

    # MultiIndex columns (rare with auto_adjust=True)?
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = list(raw.columns.get_level_values(0))
        if "Adj Close" in lvl0:
            df = raw.xs("Adj Close", level=0, axis=1)
        elif "Close" in lvl0:
            df = raw.xs("Close", level=0, axis=1)
        else:
            raise RuntimeError(f"Unexpected yfinance columns (top level): {set(lvl0)}")
    else:
        cols = set(map(str, raw.columns))
        if set(tickers).issubset(cols):
            df = raw.loc[:, tickers]  # already 1 col per ticker
        else:
            col = "Adj Close" if "Adj Close" in cols else ("Close" if "Close" in cols else None)
            if col is None:
                raise RuntimeError(f"Could not find 'Adj Close' or 'Close' in columns: {cols}")
            df = raw[[col]].rename(columns={col: tickers[0]})

    df = df.dropna(how="all")
    df.index.name = "Date"
    df.columns.name = "Ticker"
    return df

def compute_momentum_12_1(prices_daily: pd.DataFrame) -> pd.DataFrame:
    monthly = to_monthly_last(prices_daily)
    mom = monthly.shift(1) / monthly.shift(12) - 1.0
    return mom.dropna(how="all")

def select_long_short(scores: pd.DataFrame, top_n=3, bottom_n=0, when=None):
    """
    Pick top/bottom names for a given month (by score).
    """
    scores = scores.copy()
    scores.index = pd.to_datetime(scores.index).to_period("M").to_timestamp("M")

    if when is None or str(when).lower() == "last":
        m = scores.index.max()
    else:
        m_req = pd.to_datetime(when).to_period("M").to_timestamp("M")
        valid = scores.index[scores.index <= m_req]
        if len(valid) == 0:
            raise ValueError(
                f"No scores on/before {m_req.date()}. Earliest is {scores.index.min().date()}."
            )
        m = valid.max()

    srow = scores.loc[m].dropna()
    if srow.empty:
        raise ValueError(f"No non-NaN scores for {m.date()} (insufficient data).")

    longs = list(srow.nlargest(int(top_n)).index) if top_n > 0 else []
    shorts = list(srow.nsmallest(int(bottom_n)).index) if bottom_n > 0 else []
    return {"month": m, "longs": longs, "shorts": shorts}

def backtest_momentum(
    prices: pd.DataFrame, scores: pd.DataFrame, top_n=5, bottom_n=0, long_short=False
):
    """
    Simple monthly top-N momentum backtest.
    Returns: (bt_df, stats_dict)
    """
    monthly = to_monthly_last(prices)
    rets = monthly.pct_change().dropna(how="all")
    port_rets, months = [], []

    for m in rets.index:
        if m not in scores.index:
            continue
        srow = scores.loc[m].dropna()
        longs = srow.nlargest(int(top_n)).index if top_n > 0 else []
        shorts = srow.nsmallest(int(bottom_n)).index if long_short and bottom_n > 0 else []
        w = pd.Series(0.0, index=rets.columns)
        if long_short and (len(longs) + len(shorts) > 0):
            if len(longs) > 0:
                w.loc[longs] = 1.0 / len(longs)
            if len(shorts) > 0:
                w.loc[shorts] = -1.0 / len(shorts)
        elif len(longs) > 0:
            w.loc[longs] = 1.0 / len(longs)
        port_rets.append(float((w * rets.loc[m]).sum()))
        months.append(m)

    bt = pd.DataFrame({"port_ret": port_rets}, index=pd.to_datetime(months))
    eq = (1 + bt["port_ret"]).cumprod()
    if len(eq) > 0:
        cagr = eq.iloc[-1] ** (12 / len(eq)) - 1
        vol = bt["port_ret"].std(ddof=0) * np.sqrt(12) if len(bt) > 1 else np.nan
        sharpe = cagr / vol if (vol and vol > 0) else np.nan
        mdd = float((eq / eq.cummax() - 1).min())
    else:
        cagr = vol = sharpe = mdd = np.nan

    stats = {"CAGR": cagr, "VolAnn": vol, "Sharpe": sharpe, "MaxDD": mdd}
    return bt, stats

def print_benchmark_stats(bt, prices_daily, bm_ticker: str, start_dt, end_dt):
    """
    Print benchmark performance + corr with our portfolio.
    """
    print("\n=== BENCHMARK ===")
    if not bm_ticker:
        print("ticker: (none)")
        print("No benchmark requested.")
        return

    start = start_dt.isoformat() if start_dt else prices_daily.index.min().date().isoformat()
    end = end_dt.isoformat() if end_dt else prices_daily.index.max().date().isoformat()

    raw = yf.download([bm_ticker], start=start, end=end, auto_adjust=True, progress=False)
    if raw.empty:
        print("ticker: (none)")
        print("No benchmark data.")
        return

    # Flatten to one price series
    if isinstance(raw.columns, pd.MultiIndex):
        if "Adj Close" in raw.columns.get_level_values(0):
            px = raw.xs("Adj Close", level=0, axis=1)
        elif "Close" in raw.columns.get_level_values(0):
            px = raw.xs("Close", level=0, axis=1)
        else:
            px = raw.droplevel(0, axis=1)
    else:
        px = raw

    if bm_ticker in px.columns:
        s = px[bm_ticker]
    elif "Adj Close" in px.columns:
        s = px["Adj Close"]
    elif "Close" in px.columns:
        s = px["Close"]
    else:
        s = px.squeeze()

    bm_m = s.resample("ME").last().pct_change().dropna()
    bm_eq = (1 + bm_m).cumprod()

    if len(bt) > 0:
        common = bm_m.index.intersection(bt.index)
        x = bt.loc[common, "port_ret"].astype(float).to_numpy()
        y = bm_m.loc[common].astype(float).to_numpy()
        mask = np.isfinite(x) & np.isfinite(y)
        corr = float(np.corrcoef(x[mask], y[mask])[0, 1]) if mask.sum() > 2 else float("nan")
    else:
        corr = float("nan")

    n = len(bm_m)
    cagr = bm_eq.iloc[-1] ** (12 / n) - 1 if n > 0 else float("nan")
    vol = bm_m.std(ddof=0) * np.sqrt(12) if n > 1 else float("nan")
    sharpe = cagr / vol if (vol and vol > 0) else float("nan")
    mdd = float((bm_eq / bm_eq.cummax() - 1).min())

    print(f"ticker: {bm_ticker}")
    print(f"CAGR:   {cagr:.2%}")
    print(f"VolAnn: {vol:.2%}")
    print(f"Sharpe: {sharpe:.2f}")
    print(f"MaxDD:  {mdd:.2%}")
    print(f"Corr(port, bench): {corr:.2f}")

# ----------------------------
# CLI
# ----------------------------
def build_parser():
    p = argparse.ArgumentParser(description="Equity Factors & Optimizer — minimal, clean reset.")
    p.add_argument("--universe", type=str, default="AAPL,MSFT", help="Comma-separated tickers.")
    p.add_argument("--universe-file", type=str, default=None, help="Text file with one ticker per line.")
    p.add_argument("--start", type=parse_date, required=True, help="YYYY-MM-DD")
    p.add_argument("--end", type=parse_date, required=True, help="YYYY-MM-DD")
    p.add_argument("--long-only", action="store_true", help="Disable shorts.")
    p.add_argument("--top", type=int, default=5, help="Top-N longs by score.")
    p.add_argument("--benchmark", type=str, default="SPY", help="Benchmark ticker")

    # factor / fundamentals
    p.add_argument("--factor", type=str, default="mom", help="mom | value | quality | combo")
    p.add_argument("--fundamentals", type=str, default=None, help="CSV for value/quality/combo")
    p.add_argument("--weights", type=str, default="mom=0.5,value=0.25,quality=0.25", help="combo weights k=v,...")

    # optimizer snapshot & backtest
    p.add_argument("--opt", type=str, default="none", help="none | mv")
    p.add_argument("--opt-select", type=int, default=15, help="Top-K by score for optimizer universe")
    p.add_argument("--mu-scale", type=float, default=0.12, help="Annual alpha scale for scores")
    p.add_argument("--lookback", type=int, default=36, help="Months in risk window")
    p.add_argument("--shrink", type=float, default=0.2, help="Covariance shrinkage [0,1]")
    p.add_argument("--risk-aversion", type=float, default=5.0, help="MV risk aversion (gamma)")
    p.add_argument("--max-weight", type=float, default=0.15, help="Per-name cap")
    p.add_argument("--opt-backtest", action="store_true", help="Run monthly re-optimization backtest")
    p.add_argument("--tc-bps", type=float, default=5.0, help="Transaction cost (bps) per turnover")
    p.add_argument("--stab", type=float, default=0.0, help="Stability penalty (higher = lower turnover)")

    # saving
    p.add_argument("--save-csv", type=str, default=None, help="Save backtest CSV (and *_opt.csv if opt-backtest)")
    p.add_argument("--save-picks", type=str, default=None, help="Save latest-month picks to CSV")
    p.add_argument("--save-weights", type=str, default=None, help="Save snapshot optimizer weights to CSV")

    p.add_argument("-v", "--verbose", action="store_true", help="Verbose console logs")
    return p

# ----------------------------
# Main
# ----------------------------
def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.verbose:
        print("VERBOSE: on")

    # Universe
    tickers = parse_universe_str(args.universe)
    if args.universe_file:
        with open(args.universe_file, "r") as f:
            more = [ln.strip().replace(".", "-").upper() for ln in f if ln.strip()]
        tickers = list(dict.fromkeys(tickers + more))

    if args.start >= args.end:
        parser.error(f"--start ({args.start}) must be before --end ({args.end}).")

    print("=== CONFIG ===")
    print(f"universe (raw): {args.universe!r}")
    print(f"tickers (list): {tickers}")
    print(f"start (date):  {args.start}  type={type(args.start).__name__}")
    print(f"end   (date):  {args.end}  type={type(args.end).__name__}")

    # Prices
    print("\n=== DOWNLOAD ===")
    df = fetch_adj_close(tickers, args.start, args.end)
    print(f"rows: {len(df):,}  columns: {len(df.columns)}")
    print(f"date range: {df.index.min().date()} -> {df.index.max().date()}")
    print(f"tickers with data: {list(df.columns)}\n")
    print("head:")
    print(df.head())

    # Factor scores
    print("\n=== 12-1 MOMENTUM (monthly) ===")
    mom = compute_momentum_12_1(df)
    print(f"mom shape: rows={len(mom)} months  cols={len(mom.columns)} tickers")
    print(mom.tail())

    factor = (args.factor or "mom").lower().strip()
    if factor == "mom":
        score_table = mom
    elif factor in ("value", "quality", "combo"):
        if not args.fundamentals:
            parser.error("--fundamentals CSV is required for value/quality/combo.")
        fund = load_fundamentals_csv(args.fundamentals)
        if factor == "value":
            score_table = compute_value_scores(fund)
        elif factor == "quality":
            score_table = compute_quality_scores(fund)
        else:
            weights = {}
            for chunk in (args.weights or "").split(","):
                if not chunk.strip():
                    continue
                k, v = chunk.split("=")
                weights[k.strip().lower()] = float(v)
            pieces = {}
            if "mom" in weights:
                pieces["mom"] = mom
            if "value" in weights:
                pieces["value"] = compute_value_scores(fund)
            if "quality" in weights:
                pieces["quality"] = compute_quality_scores(fund)
            score_table = blend_scores(pieces, weights)
    else:
        parser.error(f"--factor {args.factor!r} not in {{mom,value,quality,combo}}")

    # Latest selection
    sel = select_long_short(score_table, top_n=int(args.top), bottom_n=0, when=None)
    print("\n=== MOMENTUM SELECTION (latest month) ===")
    print(f"month: {sel['month'].date()}  universe with signals: {score_table.columns.size}")
    print("LONGS (top by score):")
    srow = score_table.loc[sel["month"]].dropna().sort_values(ascending=False).head(int(args.top))
    for t, v in srow.items():
        print(f"  {t:<6} {v:+.2%}")
    if not args.long_only:
        print("SHORTS: (not used in long-only mode)")

    # Save picks
    if args.save_picks:
        try:
            m = sel["month"]
            s = score_table.loc[m].dropna().sort_values(ascending=False)
            longs = s.head(int(args.top)).index
            rows = [{"month": m, "ticker": t, "side": "long", "score": float(s[t])} for t in longs]
            pd.DataFrame(rows).to_csv(args.save_picks, index=False)
            print(f"saved picks -> {args.save_picks}")
        except Exception as e:
            print(f"save picks error: {e}")

    # Snapshot optimization (optional)
    if (args.opt or "none").lower().strip() == "mv":
        print("\n=== OPTIMIZATION (snapshot) ===")
        m = sel["month"]
        s = score_table.loc[m].dropna().sort_values(ascending=False)
        cand = s.head(int(args.opt_select)).index
        mu = expected_mu_from_scores(score_table, m, mu_scale_ann=float(args.mu_scale)).reindex(cand).dropna()
        Sigma = covariance_from_prices(
            df, m, lookback=int(args.lookback), shrink=float(args.shrink), tickers=list(cand)
        )
        w = optimize_mean_variance(
            mu,
            Sigma,
            risk_aversion=float(args.risk_aversion),
            max_weight=float(args.max_weight),
            long_only=bool(args.long_only),
            w_prev=None,
            stab=float(args.stab),
        )
        print("top weights:")
        for t, val in w.sort_values(ascending=False).head(10).items():
            print(f"  {t:<6} {val:.2%}")
        ret_m = float(np.dot(mu.reindex(w.index).fillna(0).values, w.values))
        vol_m = float(np.sqrt(np.dot(w.values, Sigma.reindex(index=w.index, columns=w.index).values @ w.values)))
        print(f"Ex-ante AnnRet ~ {12*ret_m:.2%}  AnnVol ~ {np.sqrt(12)*vol_m:.2%}")

        if args.save_weights:
            try:
                w.to_csv(args.save_weights, header=["weight"])
                print(f"saved weights -> {args.save_weights}")
            except Exception as e:
                print(f"save weights error: {e}")

        if args.opt_backtest:
            print("\n=== OPTIMIZED BACKTEST (monthly re-opt) ===")
            ob = run_opt_backtest(
                df,
                score_table,
                long_only=bool(args.long_only),
                top_k=int(args.opt_select),
                mu_scale_ann=float(args.mu_scale),
                lookback=int(args.lookback),
                shrink=float(args.shrink),
                risk_aversion=float(args.risk_aversion),
                max_weight=float(args.max_weight),
                tc_bps=float(args.tc_bps),
                stab=float(args.stab),
            )
            st_opt = ob["stats"]
            print(f"months: {ob['bt'].shape[0]}")
            print(f"CAGR:   {st_opt['CAGR']:.2%}")
            print(f"VolAnn: {st_opt['VolAnn']:.2%}")
            print(f"Sharpe: {st_opt['Sharpe']:.2f}")
            print(f"MaxDD:  {st_opt['MaxDD']:.2%}")
            print("\nopt backtest tail:")
            print(ob["bt"].tail())

    # Baseline (top-N) momentum backtest
    print("\n=== BACKTEST (momentum) ===")
    bt, st = backtest_momentum(
        df,
        score_table,
        top_n=int(args.top),
        bottom_n=0,
        long_short=not args.long_only,
    )
    print(f"months: {bt.shape[0]}")
    print(f"CAGR:   {st['CAGR']:.2%}")
    print(f"VolAnn: {st['VolAnn']:.2%}")
    print(f"Sharpe: {st['Sharpe']:.2f}")
    print(f"MaxDD:  {st['MaxDD']:.2%}\n")
    print("backtest tail:")
    print(bt.tail())

    # Save CSVs
    if args.save_csv:
        try:
            base = args.save_csv
            bt_path = base if base.lower().endswith(".csv") else base + ".csv"
            bt.to_csv(bt_path)
            print(f"saved csv -> {bt_path}")
        except Exception as e:
            print(f"save csv error: {e}")
        try:
            if "ob" in locals() and ob and "bt" in ob:
                opt_path = (bt_path[:-4] + "_opt.csv") if bt_path.endswith(".csv") else (bt_path + "_opt.csv")
                ob["bt"].to_csv(opt_path)
                print(f"saved csv -> {opt_path}")
        except Exception as e:
            print(f"save opt csv error: {e}")

    # Benchmark section (now safely inside main, after bt/st exist)
    print_benchmark_stats(bt, df, args.benchmark, args.start, args.end)

if __name__ == "__main__":
    main()