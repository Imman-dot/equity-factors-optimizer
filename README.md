# Equity Factors Optimizer 📊
End-to-end **factor investing framework** with 12-1 momentum signals, value & quality scores, and mean–variance portfolio optimization.

---

## Why This Project Matters
This project demonstrates my ability to connect **financial theory** with **applied coding**.  
It combines factor investing concepts (momentum, value, quality) with portfolio optimization and back-testing.  
These are the same techniques used by **quant research and trading teams** in banks and hedge funds.

## Skills Demonstrated
- Applied factor investing (momentum, value, quality, combo)  
- Portfolio construction via mean–variance optimization with shrinkage  
- Quant research workflow: data download, signal generation, back-testing, benchmarking  
- Python stack for finance: Pandas, NumPy, yfinance, SciPy  

---

## Key Features
- Factor signals: **12-1 momentum**, value, quality, and weighted blends  
- Vectorised **back-test engine** with transaction costs and rebalancing  
- Mean–variance **optimizer with shrinkage, stability, and weight caps**  
- Benchmark comparison against SPY with correlation, CAGR, Sharpe, and max drawdown  

---

## Overview
This self-directed project shows how a real-world **factor investing strategy** works.  
I combined momentum, value, and quality signals with a portfolio optimizer to simulate how an institutional desk might construct portfolios. By back-testing these rules on historical data, I tracked profits, losses, and risk to see whether the strategy could beat a simple buy-and-hold.  

The aim was to turn raw data into **smart portfolio decisions** and generate results that would impress recruiters looking for candidates who can both **analyse markets** and **implement systems**.

---

## Why I Chose This Project
I wanted a project that blends **finance theory and practical coding**, and goes beyond what most classmates attempt. Factor investing stood out because it is widely used in hedge funds and asset managers.  

Building this project forced me to:
- Research momentum and factor investing theory.  
- Implement a working portfolio optimizer in Python.  
- Benchmark against SPY to see whether I could create risk-adjusted outperformance.  

It showcases initiative and the ability to apply quant concepts independently.

---

## Problem Statement
Markets are not perfectly efficient. Academic research shows that **factors like momentum, value, and quality** can explain cross-sectional stock returns. I set out to:  
1. Compute factor signals (12-1 momentum, value, quality).  
2. Build systematic rules to select top-ranked stocks.  
3. Construct portfolios using **mean–variance optimization with shrinkage**.  
4. Back-test and compare against a benchmark (SPY).  

---

## Business Context
Factor investing is a core approach for **quantitative hedge funds, asset managers, and investment banks**.  
It is scalable, data-driven, and provides a transparent framework for alpha generation and risk control.  

Knowing how to design, test, and monitor such strategies is directly valuable for roles in **quant research, trading, and portfolio management**.

---

## Data & Tools Used
| Category     | Details |
|--------------|---------|
| **Data**     | Historical daily prices from Yahoo Finance (2018–2020) |
| **Languages**| Python |
| **Libraries**| Pandas, NumPy, Matplotlib, yfinance, SciPy |

---

## Methodology
1. **Data collection & cleaning**: pulled daily closes via Yahoo Finance, aligned series in Pandas.  
2. **Factor computation**:  
   - Momentum = 12-1 signal (exclude recent month).  
   - Value & Quality = fundamentals from CSV (extendable).  
   - Combo = weighted blend of all factors.  
3. **Selection**: pick top-N stocks each rebalance (default 5).  
4. **Portfolio construction**: mean–variance optimization with shrinkage, risk aversion, and weight caps.  
5. **Back-testing**: simulated monthly rebalances, calculated Sharpe ratio, CAGR, max drawdown.  
6. **Benchmarking**: compared against SPY for returns, vol, and correlation.  

---

## Results
- **Portfolio CAGR (2018–2020): 68.9 %**  
- **Sharpe ratio: 2.33** vs 0.66 for SPY  
- **Max drawdown: −14.0 %** vs −19.4 % for SPY  
- **Correlation with SPY: 0.76**  

✅ Outperformed the market in both returns and risk-adjusted terms.  

---

## Use of AI
During development I hit several roadblocks (e.g., handling missing Yahoo Finance data, fixing optimizer constraints, and structuring the back-test).  
Instead of getting stuck, I used **ChatGPT as a coding assistant** to:  
- Debug Python errors and understand why they happened.  
- Suggest cleaner function structures and error handling.  
- Learn new approaches (e.g., shrinkage in covariance estimation).  

All final code was reviewed, tested, and adapted by me. The AI sped up troubleshooting and gave me exposure to professional coding patterns.  

---

## Key Challenges & Solutions
- **Empty data / NaN signals** → fixed with robust date alignment and NaN handling.  
- **Covariance instability** → applied Ledoit–Wolf shrinkage and stability penalty in optimizer.  
- **Benchmark mismatch** → standardised returns at monthly frequency for proper comparison.  

---

## Takeaways
- Learned to **translate factor theory into working code**.  
- Gained experience in **portfolio optimization and risk control**.  
- About **30 % of code was AI-assisted** — I used AI for debugging and explanations, not for copy-paste coding.  
- Produced results and documentation that are **recruiter-ready**.  

---

## Improvements
1. Extend universe beyond 20 mega-cap stocks.  
2. Add more factors (low-vol, size, profitability).  
3. Run longer back-tests and robustness checks.  
4. Package as a reproducible Python library.  

---

*Last updated September 2025*
