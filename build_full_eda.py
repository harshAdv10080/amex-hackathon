"""Builds 02_full_eda.ipynb — comprehensive EDA for understanding the data."""
import nbformat as nbf
nb = nbf.v4.new_notebook(); cells=[]
def md(s): cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s))

md("""# Amex Campus Challenge R1 — Complete EDA

Goal of this notebook: **understand the 500K Premier cardmember dataset** before building the
profitability equation. Every section has a plain-language takeaway.

Deliverable reminder: Round-1 submission is an **Excel formula** over the columns, so we favor
transparent, linear-expressible relationships (no black-box model).

### Feature dictionary & category map (from problem PDF)""")

code("""import pandas as pd, numpy as np
import matplotlib.pyplot as plt, seaborn as sns
sns.set_theme(style='whitegrid'); plt.rcParams['figure.figsize']=(10,4); plt.rcParams['axes.grid']=True
pd.set_option('display.width',200); pd.set_option('display.max_columns',None)

DESC = {'f1':'avg_revolve_bal','f2':'cancel_calls','f3':'cancel_calls_collection',
 'f4':'rewards_pts_bal','f5':'total_spend','f6':'airlines_spend','f7':'other_spend',
 'f8':'entertainment_spend','f9':'lodging_spend','f10':'dining_spend','f11':'avg_risk_score',
 'f12':'login_counts','f13':'lounge_access','f14':'airline_credits_used','f15':'cab_benefit_months',
 'f16':'entertainment_credit_used','f17':'total_lend_line','f18':'consumer_lend_line',
 'f19':'num_supp_accts','f20':'active_charge_cards','f21':'rewards_redeemed',
 'f22':'emails_open','f23':'emails_click'}

CATEGORY = {
 'CM spend & balance':['f5','f6','f7','f8','f9','f10','f1'],
 'Benefit Usage':['f13','f14','f15','f16'],
 'Engagement':['f2','f3','f12','f19','f20','f22','f23'],
 'Profile / Rewards':['f11','f4','f21'],
}
for cat,cols in CATEGORY.items():
    print(f'\\n{cat}:'); [print(f'   {c:4s} {DESC[c]}') for c in cols]""")

md("""**Note:** the PDF's *Profile* category lists *Tenure* and *Riskiness*, but only a risk score
(`f11`) maps cleanly to an `f`-column — **there is no explicit tenure column** in the 23 features.
`f4`/`f21` (rewards balance/redeemed) are grouped here for convenience.""")

md("## 1. Load & basic shape")
code("""df = pd.read_csv('6a3eb196bc7a3_campus_challenge_r1_data.csv', encoding='utf-8-sig')
print('shape:', df.shape)
print('memory: %.1f MB' % (df.memory_usage(deep=True).sum()/1e6))
print('duplicate ids:', df['id'].duplicated().sum(), '| id range', df.id.min(), '-', df.id.max())
print('duplicate full rows:', df.drop(columns='id').duplicated().sum())
df.head()""")

md("## 2. Missingness — how much, and shared populations")
code("""miss = (df.isna().mean()*100).round(1).drop('id').sort_values()
lbl = [f'{c}: {DESC[c]}' for c in miss.index]
ax = plt.barh(lbl, miss.values, color='#3b6fb0'); plt.title('% missing per feature'); plt.xlabel('%')
for i,v in enumerate(miss.values): plt.text(v+0.5,i,f'{v:.0f}',va='center',fontsize=8)
plt.tight_layout(); plt.show()""")

md("### 2b. Do features go missing together? (co-missing correlation)")
code("""na = df.drop(columns='id').isna()
na_cols = na.columns[na.any()]
comiss = na[na_cols].corr()
comiss.index=[DESC[c] for c in comiss.index]; comiss.columns=[DESC[c] for c in comiss.columns]
plt.figure(figsize=(9,7)); sns.heatmap(comiss,cmap='viridis',square=True,cbar_kws={'shrink':.6})
plt.title('Correlation of MISSINGNESS (1 = always missing together)'); plt.tight_layout(); plt.show()""")
md("""**Takeaway:** `f6-f10` category spends are missing as a block (same non-spender population);
`f4`+`f21` (rewards balance & redeemed) share missingness; `f17`+`f18` lend lines share missingness.
This tells us missing = *feature not applicable* (no spend / no rewards / no lend line), so **impute 0**,
not the mean. `f23` (email clicks) missing 88% — a rare event, treat missing as 0.""")

md("## 3. Univariate summary — all numeric features")
code("""desc = df.drop(columns='id').describe().T
desc['missing_%'] = (df.drop(columns='id').isna().mean()*100).round(1)
desc['skew'] = df.drop(columns='id').skew(numeric_only=True)
desc['%_zero'] = (df.drop(columns='id')==0).mean().round(3)*100
desc.index = [f'{c}: {DESC[c]}' for c in desc.index]
desc.round(2)""")
md("""**Read the table:** high `skew` = long right tail (spends, balances, rewards).
High `%_zero` = many members with none of that behavior (e.g. revolve balance, entertainment spend).""")

md("## 4. Distributions by category")
md("### 4a. CM spend & balance")
code("""cols=['f5','f6','f7','f8','f9','f10','f1']
fig,axes=plt.subplots(2,4,figsize=(17,7))
for ax,c in zip(axes.ravel(),cols):
    s=df[c].dropna(); s=s.clip(s.quantile(.005),s.quantile(.995))
    ax.hist(s,bins=50,color='#2a6ebb'); ax.set_title(f'{c}: {DESC[c]}',fontsize=9)
axes.ravel()[-1].axis('off'); plt.tight_layout(); plt.show()""")
md("""Spends are right-skewed and zero-inflated (many members don't spend in a given category).
`f1` revolve balance: a large mass at 0 = *transactors* who pay in full, plus a tail of *revolvers*.""")

md("### 4b. Benefit usage")
code("""cols=['f13','f14','f15','f16']
fig,axes=plt.subplots(1,4,figsize=(17,3.6))
for ax,c in zip(axes,cols):
    s=df[c].dropna(); ax.hist(s,bins=40,color='#2a9d4a'); ax.set_title(f'{c}: {DESC[c]}',fontsize=9)
plt.tight_layout(); plt.show()
print('f13 lounge value counts:'); print(df.f13.value_counts(dropna=False).sort_index())
print('\\nf16 entertainment credit — note the cap at', df.f16.max())""")
md("""`f13` lounge access is a small count (0-3). `f15` cab-benefit *months* 0-11 (annual credit used).
`f16` entertainment credit used is **capped ~64.4** — a bounded annual credit, most members max it out.
`f14` airline credit used 0-200.""")

md("### 4c. Engagement")
code("""cols=['f2','f3','f12','f19','f20','f22','f23']
fig,axes=plt.subplots(2,4,figsize=(17,7))
for ax,c in zip(axes.ravel(),cols):
    ax.hist(df[c].dropna(),bins=30,color='#b0723b'); ax.set_title(f'{c}: {DESC[c]}',fontsize=9)
axes.ravel()[-1].axis('off'); plt.tight_layout(); plt.show()
for c in ['f2','f3','f19','f20']:
    print(f'{c} {DESC[c]}:', dict(df[c].value_counts(dropna=False).sort_index()))""")
md("""`f2`/`f3` cancellation & collection calls are mostly 0 (binary-ish: 0 or 1) — a churn/collection risk flag.
`f19` supplementary accounts 1-4, `f20` active charge cards 1-2. `f12` website logins spread 0-116.""")

md("### 4d. Profile / risk & rewards")
code("""fig,axes=plt.subplots(1,3,figsize=(16,3.8))
for ax,c in zip(axes,['f11','f4','f21']):
    s=df[c].dropna(); s=s.clip(s.quantile(.005),s.quantile(.995))
    ax.hist(s,bins=50,color='#8e44ad'); ax.set_title(f'{c}: {DESC[c]}',fontsize=9)
plt.tight_layout(); plt.show()
print('f11 risk quantiles:'); print(df.f11.quantile([.5,.9,.99,1]).round(4))""")
md("""`f11` risk score: near 0 for most members, thin tail to 0.33 — few high-risk members.
`f4` rewards balance & `f21` redeemed are large, skewed, and present only for ~49% (rewards-active members).""")

md("## 5. Correlations among all drivers")
code("""num=df.drop(columns='id').fillna(0)
corr=num.corr()
lab=[DESC[c] for c in corr.columns]; corr.index=lab; corr.columns=lab
plt.figure(figsize=(12,10)); sns.heatmap(corr,cmap='RdBu_r',center=0,square=True,
    annot=False,cbar_kws={'shrink':.6}); plt.title('Feature correlation (NaN=0)'); plt.tight_layout(); plt.show()
# strongest off-diagonal pairs
c2=corr.abs().where(~np.eye(len(corr),dtype=bool))
pairs=c2.unstack().dropna().sort_values(ascending=False).drop_duplicates().head(12)
print('Strongest correlated pairs:'); print(pairs.round(3))""")
md("""**Takeaway:** the spend categories correlate with each other and with rewards
(more spend -> more points), and revolve balance / lend lines cluster together (credit usage).
These clusters are the revenue and cost engines of the equation.""")

md("""## 6. Spend deep-dive — the core of profitability
### 6a. Does f5 (labelled total_spend) match the sum of category spends?""")
code("""cat_sum=df[['f6','f7','f8','f9','f10']].sum(axis=1)
tab=pd.DataFrame({'f5_total_spend':df.f5,'sum_f6_f10':cat_sum}).describe().round(0)
print(tab); print('\\ncorr(f5, category_sum) =', round(df.f5.corr(cat_sum),3))
fig,ax=plt.subplots(1,2,figsize=(15,4))
samp=df.sample(20000,random_state=0)
ax[0].scatter(samp.f5, samp[['f6','f7','f8','f9','f10']].sum(axis=1),s=4,alpha=.3)
ax[0].set_xlabel('f5 total_spend'); ax[0].set_ylabel('sum f6..f10'); ax[0].set_title('f5 vs category sum (weakly related)')
ax[1].hist(df.f5.dropna(),bins=60,color='#2a6ebb'); ax[1].set_title('f5 total_spend distribution')
plt.tight_layout(); plt.show()""")
md("""**Key finding:** `f5` scale (~3.5K) is far below the category sum (~37K) and correlation is ~0.10.
Masking scrambled the label. **Decision (per user): KEEP `f5`** as its own signal, **and** engineer
`total_category_spend = f6+f7+f8+f9+f10` as an additional feature. The equation can use both.""")

md("### 6b. Spend composition — where do Premier members spend?")
code("""catspend=df[['f6','f7','f8','f9','f10']].fillna(0)
share=catspend.sum()/catspend.sum().sum()*100
share.index=[DESC[c] for c in share.index]
ax=share.sort_values().plot.barh(color='#2a6ebb'); ax.set_title('Share of total category spend (%)')
for i,v in enumerate(share.sort_values()): ax.text(v+.3,i,f'{v:.1f}%',va='center')
plt.tight_layout(); plt.show()""")
md("""'Other spend' dominates, then airlines/dining — consistent with an affluent-traveler base.
Airlines & lodging matter disproportionately for **cost** because they earn 5x reward points.""")

md("## 7. Revolve behavior — transactors vs revolvers")
code("""rev=df.f1.fillna(0)
print('members with zero revolve balance: %.1f%%' % ((rev==0).mean()*100))
fig,ax=plt.subplots(1,2,figsize=(15,4))
ax[0].hist(rev[rev>0].clip(upper=rev.quantile(.99)),bins=50,color='#c0392b')
ax[0].set_title('Revolve balance among revolvers (f1>0)')
# revolve vs risk
samp=df.sample(30000,random_state=1)
ax[1].scatter(samp.f1, samp.f11,s=4,alpha=.2,color='#8e44ad')
ax[1].set_xlabel('revolve balance f1'); ax[1].set_ylabel('risk f11'); ax[1].set_title('Revolve vs risk score')
plt.tight_layout(); plt.show()""")
md("""Revolvers (f1>0) generate interest revenue but higher-balance members also tend to carry more risk.
Profitability must **credit revolve interest** while **debiting expected loss** (risk x exposure).""")

md("## 8. Data-quality issues to handle in the equation")
code("""print('negative other_spend (f7) rows:', int((df.f7<0).sum()), '| min', df.f7.min())
print('f16 capped at max value share: %.1f%%' % ((df.f16==df.f16.max()).mean()*100))
nn=df.drop(columns='id').notna().sum(axis=1)
print('rows with <10 non-null features:', int((nn<10).sum()))
print('non-null feature count per row (quantiles):'); print(nn.quantile([0,.05,.5,.95,1]).astype(int))""")
md("""**Handle:** clip negative `f7` to 0 for revenue; `f16` is a bounded credit (fine as-is);
sparse rows are low-activity members (their profit proxy will be small, which is correct).""")

md("""## 9. Insights summary → implications for the profitability equation

**Revenue signals:** category spends `f6-f10` (interchange), `f5` (keep as independent spend signal),
revolve balance `f1` (interest), lend lines `f17`/`f18` (interest), annual fee (constant).

**Cost signals:** reward points earned (weighted spend, 5x travel/lodging), benefit credits used
`f13`-`f16`, expected loss = `f11` x exposure, servicing calls `f2`/`f3`.

**Data rules baked in:** impute missing spend/rewards/lend as 0; clip negative spend; keep `f5`
alongside engineered `total_category_spend`.

**Because the submission is a single Excel formula**, the equation stays linear/transparent:
`Profit = Σ(revenue terms) − Σ(cost terms)`, each term a coefficient × column. Next notebook builds
and stress-tests it.""")

nb['cells']=cells; nbf.write(nb,'02_full_eda.ipynb')
print('built 02_full_eda.ipynb with',len(cells),'cells')
