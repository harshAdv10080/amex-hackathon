import pandas as pd
import numpy as np

DESC = {
    'f1':'avg_revolve_bal','f2':'cancel_calls','f3':'cancel_calls_collection',
    'f4':'rewards_pts_bal','f5':'total_spend','f6':'airlines_spend','f7':'other_spend',
    'f8':'entertainment_spend','f9':'lodging_spend','f10':'dining_spend','f11':'avg_risk_score',
    'f12':'login_counts','f13':'lounge_access','f14':'airline_credits_used','f15':'cab_benefit',
    'f16':'entertainment_credit_used','f17':'total_lend_line','f18':'consumer_lend_line',
    'f19':'num_supp_accts','f20':'active_charge_cards','f21':'rewards_redeemed','f22':'emails_open','f23':'emails_click',
}

df = pd.read_csv('6a3eb196bc7a3_campus_challenge_r1_data.csv', encoding='utf-8-sig')
print('shape', df.shape)
print('cols', list(df.columns))
print('\ndtypes:\n', df.dtypes)
print('\nmissing % :')
print((df.isna().mean()*100).round(1))
print('\ndescribe:')
with pd.option_context('display.max_columns', None, 'display.width', 200):
    print(df.describe().round(2).T)
# fully-null row check (truncated rows)
n_allnull_feats = df.drop(columns=['id']).isna().all(axis=1).sum()
print('\nrows with all features null:', n_allnull_feats)
# how many non-null feature values per row distribution
print('\nnon-null feature count per row quantiles:')
print(df.drop(columns=['id']).notna().sum(axis=1).quantile([0,.1,.5,.9,1]))
