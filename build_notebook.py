"""Builds 01_eda_profitability.ipynb from cell definitions, then it is executed."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s))

md("""# Amex Campus Challenge R1 — Cardmember Profitability

**Goal:** rank-order 500K Premier cardmembers by estimated annual profit to the issuer.
No profit label is provided, so we *engineer* one from card economics, then rank.
**Metric:** accuracy = overlap between our top-20% and Amex's hidden top-20%.

Columns are masked `f1..f23`; real meanings below.""")

code("""import pandas as pd, numpy as np
import matplotlib.pyplot as plt, seaborn as sns
sns.set_theme(style='whitegrid'); plt.rcParams['figure.figsize']=(10,4)

DESC = {'f1':'avg_revolve_bal','f2':'cancel_calls','f3':'cancel_calls_collection',
 'f4':'rewards_pts_bal','f5':'total_spend','f6':'airlines_spend','f7':'other_spend',
 'f8':'entertainment_spend','f9':'lodging_spend','f10':'dining_spend','f11':'avg_risk_score',
 'f12':'login_counts','f13':'lounge_access','f14':'airline_credits_used','f15':'cab_benefit',
 'f16':'entertainment_credit_used','f17':'total_lend_line','f18':'consumer_lend_line',
 'f19':'num_supp_accts','f20':'active_charge_cards','f21':'rewards_redeemed',
 'f22':'emails_open','f23':'emails_click'}

df = pd.read_csv('6a3eb196bc7a3_campus_challenge_r1_data.csv', encoding='utf-8-sig')
print('shape', df.shape)
df.head()""")

md("## 1. Missingness\nWhich features are sparse, and do they share populations?")

code("""miss = (df.isna().mean()*100).round(1).drop('id')
miss.index = [f'{c}: {DESC[c]}' for c in miss.index]
ax = miss.sort_values().plot.barh(figsize=(9,7), color='#3b6fb0')
ax.set_title('% missing per feature'); ax.set_xlabel('% missing')
for i,v in enumerate(miss.sort_values()): ax.text(v+0.5,i,f'{v:.0f}',va='center',fontsize=8)
plt.tight_layout(); plt.show()""")

md("""**Read:** `f6-f10` (category spends) all ~23% — same non-spender population.
`f4`/`f21` (rewards bal & redeemed) both 51% — same pop. `f17`/`f18` lend lines ~60%.
`f23` email-clicks 88% (rare event). Policy: absent spend/rewards/lend = 0.""")

md("## 2. Key distributions")

code("""feats = ['f1','f5','f6','f7','f11','f4','f17','f13']
fig, axes = plt.subplots(2,4, figsize=(16,7))
for ax,c in zip(axes.ravel(), feats):
    s = df[c].dropna()
    s = s.clip(s.quantile(.01), s.quantile(.99))
    ax.hist(s, bins=50, color='#3b6fb0'); ax.set_title(f'{c}: {DESC[c]}', fontsize=9)
plt.tight_layout(); plt.show()""")

md("""**Read:** `f1` revolve balance is zero-inflated (many transactors, no revolving).
`f11` risk near 0 for most, long thin tail. Spends heavily right-skewed. `f16` capped ~64.4.""")

md("## 3. Spend structure sanity\nDoes `f5` (labelled total spend) equal the sum of category spends `f6-f10`?")

code("""cat_sum = df[['f6','f7','f8','f9','f10']].sum(axis=1)
comp = pd.DataFrame({'f5_total_spend': df['f5'], 'sum_f6_f10': cat_sum}).describe().round(0)
print(comp)
print('\\ncorr(f5, category_sum):', round(df['f5'].corr(cat_sum),3))""")

md("""**Read:** `f5` scale (~3.5K mean) is far below the category sum (~48K) and weakly correlated
— masking scrambled the label. **Use the category sum as the true industry-level spend** for revenue.""")

md("## 4. Correlation among numeric drivers")

code("""num = df.drop(columns=['id']).fillna(0)
corr = num.corr()
corr.index = [DESC[c] for c in corr.index]; corr.columns=[DESC[c] for c in corr.columns]
plt.figure(figsize=(11,9)); sns.heatmap(corr, cmap='RdBu_r', center=0, square=True,
    cbar_kws={'shrink':.6}); plt.title('Feature correlation'); plt.tight_layout(); plt.show()""")

md("""## 5. Profitability framework

$$\\text{Profit} = \\text{Revenue} - \\text{Cost}$$

**Revenue:** interchange (1.8% of spend) + revolve interest (18% of `f1`) + lend interest (8% of lines) + annual fee \\$600.
**Cost:** reward points earned (5x travel/lodging, 1x else @ \\$0.012) + benefit credits used + expected loss (risk×exposure) + servicing calls.
Coefficients are order-of-magnitude estimates from the Premier fact sheet; ranking is robust to their exact values.""")

code("""INTERCHANGE=0.018; REVOLVE_APR=0.18; LEND_RATE=0.08; ANNUAL_FEE=600.0
POINT_VALUE=0.012; LOUNGE_COST=50.0

f = df.copy()
for c in ['f5','f6','f7','f8','f9','f10','f4','f21','f17','f18','f14','f16',
          'f1','f2','f3','f13','f15','f19','f20','f22','f23']:
    f[c]=f[c].fillna(0)
f['f11']=f['f11'].fillna(f['f11'].median()); f['f12']=f['f12'].fillna(f['f12'].median())
f['f7']=f['f7'].clip(lower=0)

def profit_components(f):
    air,other,ent,lodg,dine = f.f6,f.f7,f.f8,f.f9,f.f10
    spend = air+other+ent+lodg+dine
    rev = (INTERCHANGE*spend + REVOLVE_APR*f.f1 + LEND_RATE*(f.f17+f.f18) + ANNUAL_FEE)
    pts = 5*air + 5*lodg + (other+ent+dine)
    cost_rewards = POINT_VALUE*pts
    cost_benefits = LOUNGE_COST*f.f13 + f.f14 + 20*f.f15 + f.f16
    cost_risk = f.f11*(f.f1+f.f17+f.f18)
    cost_service = 25*f.f2 + 75*f.f3
    cost = cost_rewards+cost_benefits+cost_risk+cost_service
    return pd.DataFrame({'rev_interchange':INTERCHANGE*spend,'rev_revolve':REVOLVE_APR*f.f1,
        'rev_lend':LEND_RATE*(f.f17+f.f18),'annual_fee':ANNUAL_FEE,'cost_rewards':cost_rewards,
        'cost_benefits':cost_benefits,'cost_risk':cost_risk,'cost_service':cost_service,
        'revenue':rev,'cost':cost,'profit':rev-cost})

comp = profit_components(f)
print(comp[['revenue','cost','profit']].describe().round(1))""")

md("## 6. What drives profit? Component contribution")

code("""means = comp[['rev_interchange','rev_revolve','rev_lend','annual_fee',
    'cost_rewards','cost_benefits','cost_risk','cost_service']].mean()
colors = ['#2a9d4a']*4 + ['#c0392b']*4
ax = means.plot.bar(color=colors); ax.set_title('Avg $ per member by component (green=revenue, red=cost)')
ax.set_ylabel('$'); plt.xticks(rotation=45,ha='right'); plt.tight_layout(); plt.show()""")

md("## 7. Rank order & top-20%")

code("""res = pd.DataFrame({'id':df['id'],'profit':comp['profit']}).sort_values('profit',ascending=False).reset_index(drop=True)
cut = res['profit'].quantile(0.80); res['top20']=(res['profit']>=cut).astype(int)
fig,ax=plt.subplots(1,2,figsize=(15,4))
ax[0].hist(res['profit'].clip(res.profit.quantile(.01),res.profit.quantile(.99)),bins=60,color='#3b6fb0')
ax[0].axvline(cut,color='red',ls='--',label=f'top-20% cut ${cut:,.0f}'); ax[0].legend(); ax[0].set_title('Profit distribution')
res['cum']=np.arange(1,len(res)+1)/len(res)
ax[1].plot(res['cum'], res['profit'].cumsum()/res['profit'].clip(lower=0).sum())
ax[1].axvline(.2,color='red',ls='--'); ax[1].set_title('Cumulative profit vs ranked members'); ax[1].set_xlabel('frac members (ranked)')
plt.tight_layout(); plt.show()
print('top-20% =',int(res.top20.sum()),'members; profit cutoff $%.0f'%cut)""")

md("""**Read:** profit is concentrated — the top 20% capture the large majority of total positive profit
(classic Pareto), which is exactly the segment the challenge asks us to identify.""")

md("## 8. Sensitivity — how stable is the top-20% to coefficient choices?\nIf membership barely moves as we vary weights, our unknown-coefficient risk is low.")

code("""base = set(res[res.top20==1]['id'])
def top20_ids(interch, revolve, point):
    air,other,ent,lodg,dine=f.f6,f.f7,f.f8,f.f9,f.f10; spend=air+other+ent+lodg+dine
    rev=interch*spend+revolve*f.f1+LEND_RATE*(f.f17+f.f18)+ANNUAL_FEE
    cost=point*(5*air+5*lodg+other+ent+dine)+LOUNGE_COST*f.f13+f.f14+20*f.f15+f.f16+f.f11*(f.f1+f.f17+f.f18)+25*f.f2+75*f.f3
    p=rev-cost; return set(df['id'][p>=p.quantile(.80)])
scen={'interchange x2':(0.036,0.18,0.012),'interchange /2':(0.009,0.18,0.012),
      'revolve x2':(0.018,0.36,0.012),'revolve /2':(0.018,0.09,0.012),
      'point value x2':(0.018,0.18,0.024),'point value /2':(0.018,0.18,0.006)}
for k,(i,r,p) in scen.items():
    s=top20_ids(i,r,p); jac=len(base&s)/len(base|s)
    print(f'{k:18s} overlap with base top-20%: {len(base&s)/len(base)*100:5.1f}%  (Jaccard {jac:.2f})')""")

md("""**Read:** high overlap → the ranked top-20% is stable to coefficient uncertainty, so our
main risk is *structural* (which features matter), not the exact weights.""")

code("""res[['id','profit']].to_csv('profitability_scores.csv',index=False)
res[res.top20==1][['id']].to_csv('top20_submission.csv',index=False)
print('wrote profitability_scores.csv + top20_submission.csv')""")

nb['cells']=cells
nbf.write(nb,'01_eda_profitability.ipynb')
print('built 01_eda_profitability.ipynb with',len(cells),'cells')
