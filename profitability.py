"""
Amex Campus Challenge R1 — Cardmember Profitability Framework.

Goal: rank-order 500K Premier cardmembers by estimated annual profit to issuer.
No profitability label is given, so we ENGINEER one from card economics
(problem-statement images), then rank. Metric = accuracy of top-20% overlap.

Profit = Revenue - Cost   (per member, annual, USD-scale proxy)

Coefficients are order-of-magnitude estimates from the Premier Card fact sheet:
  annual fee $500-750; rewards 5x air/travel & prepaid hotels, 1x else,
  point ~= $0.012; interchange ~1.8% of spend; revolve APR ~18% net;
  lend line interest ~8% on drawn balance; lounge ~$50/visit;
  annual credits (cab/air/entertainment) are issuer costs when used.
"""
import numpy as np
import pandas as pd

CSV = '6a3eb196bc7a3_campus_challenge_r1_data.csv'

# ---- economics coefficients (tunable) ----
INTERCHANGE = 0.018      # revenue per $ spend
REVOLVE_APR = 0.18       # net interest margin on avg revolve balance
LEND_RATE = 0.08         # interest on lend line (line amount as proxy for balance)
ANNUAL_FEE = 600.0       # flat; constant -> no effect on ranking but keep for interpretability
POINT_VALUE = 0.012      # issuer cost per reward point ($)
LOUNGE_COST = 50.0       # per lounge visit
RISK_APR_LOSS = 1.0      # multiplier: expected loss = risk_score * exposure


def load():
    df = pd.read_csv(CSV, encoding='utf-8-sig')
    f = df.copy()
    # missing-value policy by feature semantics
    spend_cols = ['f5', 'f6', 'f7', 'f8', 'f9', 'f10']
    zero_cols = spend_cols + ['f4', 'f21', 'f17', 'f18', 'f14', 'f16']  # absent = none
    for c in zero_cols:
        f[c] = f[c].fillna(0)
    for c in ['f1', 'f2', 'f3', 'f13', 'f15', 'f19', 'f20', 'f22', 'f23']:
        f[c] = f[c].fillna(0)
    f['f11'] = f['f11'].fillna(f['f11'].median())     # risk unknown -> typical
    f['f12'] = f['f12'].fillna(f['f12'].median())
    # spend can't be negative for revenue purposes; clip f7 outliers
    f['f7'] = f['f7'].clip(lower=0)
    return df, f


def profitability(f):
    # category spends
    air, other, ent, lodg, dine = f.f6, f.f7, f.f8, f.f9, f.f10
    total_spend = air + other + ent + lodg + dine

    # ---- REVENUE ----
    rev_interchange = INTERCHANGE * total_spend
    rev_revolve = REVOLVE_APR * f.f1                      # avg revolve balance
    rev_lend = LEND_RATE * (f.f17 + f.f18)                # lend + consumer lend line
    revenue = rev_interchange + rev_revolve + rev_lend + ANNUAL_FEE

    # ---- COST ----
    # reward points earned this year (5x travel/lodging, 1x else) * point value
    pts_earned = 5 * air + 5 * lodg + 1 * (other + ent + dine)
    cost_rewards = POINT_VALUE * pts_earned
    # benefit-credit usage: lounge visits + annual credits actually consumed
    cost_benefits = (LOUNGE_COST * f.f13 + f.f14 + f.f15 * 20.0 + f.f16)
    # expected credit loss: risk score * revolving+lend exposure
    exposure = f.f1 + f.f17 + f.f18
    cost_risk = RISK_APR_LOSS * f.f11 * exposure
    # servicing: cancellation/collection calls (attrition + collection effort)
    cost_service = 25.0 * f.f2 + 75.0 * f.f3
    cost = cost_rewards + cost_benefits + cost_risk + cost_service

    return revenue - cost, dict(revenue=revenue, cost=cost,
                                rev_interchange=rev_interchange, rev_revolve=rev_revolve,
                                cost_rewards=cost_rewards, cost_benefits=cost_benefits,
                                cost_risk=cost_risk)


def main():
    df, f = load()
    profit, parts = profitability(f)
    out = pd.DataFrame({'id': df['id'], 'profit': profit})
    out = out.sort_values('profit', ascending=False).reset_index(drop=True)

    n = len(out)
    top20_cut = out['profit'].quantile(0.80)
    out['top20'] = (out['profit'] >= top20_cut).astype(int)

    print('rows', n)
    print('profit describe:\n', out['profit'].describe().round(1))
    print('\ncomponent means:')
    for k, v in parts.items():
        print(f'  {k:16s} {np.mean(v):12.1f}')
    print('\ntop-20% count:', int(out['top20'].sum()))
    out.to_csv('profitability_scores.csv', index=False)
    out[out['top20'] == 1][['id']].to_csv('top20_submission.csv', index=False)
    print('wrote profitability_scores.csv + top20_submission.csv')


if __name__ == '__main__':
    main()
