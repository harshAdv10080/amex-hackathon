# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Working directory for the **American Express Campus Challenge 2026, Round 1** — a data-analytics competition, not a software project. There is no application code, build system, or test suite here yet. The repo currently holds only the raw dataset and the problem-statement screenshots (`WhatsApp Image *.jpeg`). Any code you add (EDA notebooks, modeling scripts, submission generators) is greenfield.

## Round 1 rules (from `6a3ea743b1106_campus_challenge26_r1.pdf`, Guidelines slide)

- Use **existing variables only**; do **not** use `id`/identifier variables in the equation.
- Do **not** add rows or alter the shared data; the solution must run on **all** unique_identifiers (all 500K).
- Submit **one file**: the deliverable is a single **Excel formula** over the columns → keep the equation **linear / transparent** (no black-box ML), expressible as `Σ revenue terms − Σ cost terms`.
- **Keep `f5` (total_spend)** as its own signal even though corr with category sum is ~0.10; also engineer `total_category_spend = f6+..+f10`. Remove nothing; add custom features on top.
- The equation should be **real-world scalable** (favors a transparent economic formula over a black box).
- **Max 10 submissions**; public leaderboard ranks by best score. Amex audits for gaming; plagiarism = disqualification.

## The task

Build a **profitability framework** that rank-orders ~500K Amex Premier cardmembers by estimated profitability to the issuer. Design a framework/equation combining **revenues and costs** to score and prioritize the most profitable customers.

- **Evaluation metric: accuracy** = % overlap between the actual top-20% most-profitable cardmembers and the top-20% your model identifies. This is a **ranking / top-decile identification** problem, not a regression on an exact profitability value — anything that improves the ordering of the top 20% helps the score.
- Dataset is split 70/30. Public leaderboard scores accuracy on 70%; private (hidden) leaderboard scores on 30%.
- No ground-truth profitability label is provided — the target must be engineered from the features (revenue drivers minus cost drivers), reflecting the Premier Card's economics (annual fee $500–$750, rewards 1x–5x CC points, annual lifestyle/travel credits, lounge access, lending lines, insurance/protection costs).

## Data

`6a3eb196bc7a3_campus_challenge_r1_data.csv` — 500K rows (~53 MB), columns `id, f1..f23`. **The header uses masked names `f1`–`f23`; the real meanings are only in the screenshots.** Feature dictionary:

| col | meaning | col | meaning |
|-----|---------|-----|---------|
| f1  | Avg revolve balance (12m)      | f13 | Lounge access count |
| f2  | Cancellation calls (12m)       | f14 | Credits used in airlines |
| f3  | Cancellation calls due to collection | f15 | Cab benefits usage |
| f4  | Rewards points balance         | f16 | Entertainment credit used amount |
| f5  | Total spend (12m)              | f17 | Total lend line amount |
| f6  | Airlines spend (12m)           | f18 | Total consumer lend line amount |
| f7  | Other spend (12m)              | f19 | Number of supplementary accounts |
| f8  | Entertainment spend (12m)      | f20 | Count of active charge cards |
| f9  | Lodging spend (12m)            | f21 | Rewards points redeemed (12m) |
| f10 | Dining spend (12m)             | f22 | Emails opened (last 6m) |
| f11 | Avg risk score (12m)           | f23 | Emails clicked (last 6m) |
| f12 | Login counts to website        |     | |

Feature categories: **CM spend & balance** (industry-level spends, revolve behavior), **Benefit usage** (lounge visits, cab-credit months), **Engagement** (cancel calls, website logins, # cards), **Profile** (tenure, riskiness).

Data notes to handle before modeling:
- File has a **UTF-8 BOM** on the `id` header (`﻿id`) — strip it or use `pd.read_csv(..., encoding='utf-8-sig')`.
- **Heavy missingness**: many rows leave spend/lend/reward columns blank (empty fields between commas). Some rows also appear truncated. Impute or handle NaNs deliberately per feature semantics (missing spend ≈ 0 vs. missing risk score ≈ unknown).
- Mixed magnitudes and scientific notation (e.g. `4.04E-05`); scale features before any distance/linear method.

## Environment & commands

Python data-science stack. **The system `python3` lacks matplotlib/numpy** — run everything through the conda `SSP` env:

```bash
conda run -n SSP python3 your_script.py
conda run -n SSP jupyter notebook
```

There is no build/lint/test harness. If you add scripts, keep the raw CSV out of any commits (it is large) — prefer a `.gitignore` for `*.csv` and image files.

## Working approach

- A submission is a ranked list identifying the top-20% profitable `id`s, so optimize for **rank ordering of the top quintile**, not absolute error.
- Engineer the profitability proxy from first principles: **revenue** (interchange from spend f5–f10, revolve interest from f1, annual fee, lending interest from f17/f18) **minus cost** (rewards liability from f4/f21, benefit-credit usage f14–f16, servicing/risk from f2/f3/f11). Validate the proxy's top-20% against held-out folds before trusting the leaderboard.
