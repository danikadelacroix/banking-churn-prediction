"""
generate_data.py
Creates realistic synthetic banking churn dataset.
- 8,101 train rows, 2,026 test rows
- 97 features across 8 categories
- ~16.1% churn rate
- Churn is driven by real signals (not random) so the model can learn
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

N_TOTAL = 10127   # 8101 train + 2026 test

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def generate_banking_dataset(n=N_TOTAL):
    df = pd.DataFrame()
    df['customer_id'] = [f'CUST{str(i).zfill(6)}' for i in range(1, n+1)]

    # ── 1. Customer Profile ──────────────────────────────────────────────────
    df['age'] = np.random.normal(42, 12, n).clip(18, 80).astype(int)
    df['gender'] = np.random.choice(['Male', 'Female', 'Other'], n, p=[0.52, 0.46, 0.02])
    df['region'] = np.random.choice(['North', 'South', 'East', 'West', 'Central'], n,
                                     p=[0.22, 0.25, 0.18, 0.20, 0.15])
    df['city_tier'] = np.random.choice([1, 2, 3], n, p=[0.35, 0.40, 0.25])
    df['annual_income'] = np.random.lognormal(11.5, 0.6, n).clip(100000, 5000000).astype(int)
    df['employment_type'] = np.random.choice(
        ['Salaried', 'Self-Employed', 'Business', 'Retired', 'Student'],
        n, p=[0.55, 0.20, 0.15, 0.07, 0.03])
    df['occupation_category'] = np.random.choice(
        ['IT', 'Finance', 'Healthcare', 'Education', 'Retail', 'Manufacturing', 'Government', 'Other'],
        n, p=[0.18, 0.12, 0.10, 0.08, 0.12, 0.10, 0.10, 0.20])
    df['marital_status'] = np.random.choice(['Married', 'Single', 'Divorced', 'Widowed'],
                                              n, p=[0.58, 0.30, 0.09, 0.03])
    df['dependents'] = np.random.choice([0, 1, 2, 3, 4], n, p=[0.20, 0.25, 0.35, 0.15, 0.05])

    # ── 2. Relationship & Tenure ─────────────────────────────────────────────
    df['tenure_years'] = np.random.exponential(4, n).clip(0.1, 20).round(1)
    df['relationship_manager_assigned'] = (np.random.random(n) > 0.45).astype(int)
    df['onboarding_channel'] = np.random.choice(
        ['Branch', 'Online', 'App', 'DSA', 'Referral'], n, p=[0.30, 0.25, 0.20, 0.15, 0.10])
    df['primary_bank_flag'] = (np.random.random(n) > 0.30).astype(int)

    # ── 3. Account & Transaction Behaviour ───────────────────────────────────
    df['account_balance'] = np.random.lognormal(10.5, 1.2, n).clip(0, 10000000).astype(int)
    df['avg_monthly_balance'] = (df['account_balance'] * np.random.uniform(0.6, 1.1, n)).astype(int)
    df['min_balance_breaches'] = np.random.poisson(0.8, n).clip(0, 12)
    df['account_inactivity_days'] = np.random.exponential(15, n).clip(0, 365).astype(int)
    df['txn_count_q1'] = np.random.poisson(28, n).clip(0, 200)
    df['txn_count_q2'] = np.random.poisson(26, n).clip(0, 200)
    df['txn_count_q3'] = np.random.poisson(25, n).clip(0, 200)
    df['txn_count_q4'] = np.random.poisson(22, n).clip(0, 200)
    df['avg_txn_value'] = np.random.lognormal(8, 1, n).clip(100, 500000).astype(int)
    df['total_debit_6m'] = (df['avg_txn_value'] * df['txn_count_q4'] * np.random.uniform(1.5, 2.5, n)).astype(int)
    df['total_credit_6m'] = (df['total_debit_6m'] * np.random.uniform(0.8, 1.3, n)).astype(int)
    df['international_txn_count'] = np.random.poisson(1.2, n).clip(0, 50)
    df['cash_withdrawal_ratio'] = np.random.beta(2, 5, n).round(3)
    df['upi_txn_count_monthly'] = np.random.poisson(18, n).clip(0, 200)
    df['neft_rtgs_count_monthly'] = np.random.poisson(3, n).clip(0, 50)
    df['cheque_usage_monthly'] = np.random.poisson(1.5, n).clip(0, 20)

    # ── 4. Product Holding ───────────────────────────────────────────────────
    df['has_savings_account'] = np.ones(n, dtype=int)  # all have savings
    df['has_current_account'] = (np.random.random(n) > 0.65).astype(int)
    df['has_fd'] = (np.random.random(n) > 0.55).astype(int)
    df['has_rd'] = (np.random.random(n) > 0.70).astype(int)
    df['has_home_loan'] = (np.random.random(n) > 0.65).astype(int)
    df['has_personal_loan'] = (np.random.random(n) > 0.72).astype(int)
    df['has_auto_loan'] = (np.random.random(n) > 0.80).astype(int)
    df['has_insurance'] = (np.random.random(n) > 0.60).astype(int)
    df['has_demat_account'] = (np.random.random(n) > 0.75).astype(int)
    df['has_mutual_fund'] = (np.random.random(n) > 0.68).astype(int)
    df['num_products'] = (df[['has_current_account','has_fd','has_rd','has_home_loan',
                                'has_personal_loan','has_auto_loan','has_insurance',
                                'has_demat_account','has_mutual_fund']].sum(axis=1) + 1)

    # ── 5. Credit Card & Loan Behaviour ─────────────────────────────────────
    df['credit_card_active'] = (np.random.random(n) > 0.45).astype(int)
    df['credit_limit'] = np.where(df['credit_card_active'],
                                   np.random.lognormal(10.5, 0.7, n).clip(10000, 1000000).astype(int), 0)
    df['credit_utilization'] = np.where(df['credit_card_active'],
                                          np.random.beta(2, 3, n).round(3), 0.0)
    df['credit_score'] = np.random.normal(720, 80, n).clip(300, 900).astype(int)
    df['missed_emi_count'] = np.random.poisson(0.3, n).clip(0, 12)
    df['loan_to_income_ratio'] = np.random.beta(2, 4, n).round(3)
    df['credit_card_spend_monthly'] = np.where(df['credit_card_active'],
                                                 np.random.lognormal(9, 1, n).clip(0, 500000).astype(int), 0)
    df['credit_card_payments_ontime_pct'] = np.where(df['credit_card_active'],
                                                       np.random.beta(7, 2, n).round(3), 0.0)
    df['overlimit_incidents'] = np.random.poisson(0.2, n).clip(0, 10)

    # ── 6. Digital Banking Engagement ────────────────────────────────────────
    df['mobile_app_logins_monthly'] = np.random.poisson(12, n).clip(0, 100)
    df['last_app_login_days_ago'] = np.random.exponential(10, n).clip(0, 365).astype(int)
    df['netbanking_logins_monthly'] = np.random.poisson(6, n).clip(0, 60)
    df['digital_txn_ratio'] = np.random.beta(5, 2, n).round(3)
    df['feature_usage_score'] = np.random.beta(3, 2, n).round(3)
    df['app_rating'] = np.where(np.random.random(n) > 0.44,
                                 np.random.choice([1,2,3,4,5], n, p=[0.05,0.10,0.20,0.40,0.25]),
                                 np.nan)   # 56% missing as stated
    df['push_notification_enabled'] = (np.random.random(n) > 0.35).astype(int)
    df['biometric_login_enabled'] = (np.random.random(n) > 0.40).astype(int)
    df['chatbot_interactions_monthly'] = np.random.poisson(1.5, n).clip(0, 20)

    # ── 7. Service & Complaint History ───────────────────────────────────────
    df['complaints_raised_12m'] = np.random.poisson(0.6, n).clip(0, 10)
    df['complaints_resolved_12m'] = np.minimum(
        df['complaints_raised_12m'],
        np.random.poisson(0.5, n).clip(0, 10))
    df['escalated_complaints'] = np.random.poisson(0.1, n).clip(0, 5)
    df['avg_resolution_days'] = np.random.exponential(3, n).clip(0, 30).round(1)
    df['branch_visits_6m'] = np.random.poisson(2.5, n).clip(0, 30)
    df['call_center_interactions_6m'] = np.random.poisson(1.8, n).clip(0, 20)
    df['nps_score'] = np.random.choice(range(0, 11), n,
                                        p=[0.04,0.03,0.04,0.05,0.06,0.08,0.10,0.15,0.20,0.15,0.10])
    df['satisfaction_score'] = np.random.choice([1,2,3,4,5], n,
                                                  p=[0.05,0.10,0.20,0.40,0.25])
    df['survey_responded'] = (np.random.random(n) > 0.55).astype(int)

    # ── 8. Marketing & Retention Response ────────────────────────────────────
    df['campaigns_contacted'] = np.random.poisson(4, n).clip(0, 20)
    df['campaigns_responded'] = np.minimum(
        df['campaigns_contacted'],
        np.random.poisson(1.5, n).clip(0, 10))
    df['retention_offer_made'] = (np.random.random(n) > 0.70).astype(int)
    df['retention_offer_accepted'] = np.where(
        df['retention_offer_made'],
        (np.random.random(n) > 0.60).astype(int), 0)
    df['competitor_awareness'] = (np.random.random(n) > 0.55).astype(int)
    df['interest_rate_sensitivity'] = np.random.choice(['Low','Medium','High'], n,
                                                         p=[0.35,0.40,0.25])
    df['preferred_contact_channel'] = np.random.choice(
        ['Email','SMS','WhatsApp','Call','None'], n, p=[0.25,0.30,0.20,0.15,0.10])
    df['last_contacted_days_ago'] = np.random.exponential(20, n).clip(0, 365).astype(int)
    df['promo_email_open_rate'] = np.random.beta(2, 5, n).round(3)

    # ── Additional numeric features to reach ~97 ─────────────────────────────
    df['salary_credit_regular'] = (np.random.random(n) > 0.35).astype(int)
    df['salary_credit_months'] = np.where(df['salary_credit_regular'],
                                            np.random.poisson(18, n).clip(1, 120), 0)
    df['fixed_deposit_renewal_count'] = np.where(df['has_fd'],
                                                    np.random.poisson(1.5, n).clip(0, 10), 0)
    df['loan_prepayment_count'] = np.where(
        df['has_home_loan'] | df['has_personal_loan'],
        np.random.poisson(0.5, n).clip(0, 5), 0)
    df['account_age_months'] = (df['tenure_years'] * 12).astype(int)
    df['balance_growth_rate_yoy'] = np.random.normal(0.05, 0.15, n).round(3)
    df['spend_growth_rate_qoq'] = np.random.normal(0.02, 0.12, n).round(3)
    df['wallet_linked'] = (np.random.random(n) > 0.50).astype(int)
    df['emi_auto_debit_active'] = (np.random.random(n) > 0.45).astype(int)
    df['locker_facility'] = (np.random.random(n) > 0.85).astype(int)
    df['forex_card_active'] = (np.random.random(n) > 0.88).astype(int)
    df['nri_account'] = (np.random.random(n) > 0.92).astype(int)
    df['kyc_status'] = np.random.choice(['Complete','Pending','Expired'], n, p=[0.88, 0.08, 0.04])
    df['customer_segment'] = np.random.choice(
        ['Mass', 'Mass Affluent', 'Affluent', 'HNI', 'UHNI'], n, p=[0.40,0.30,0.18,0.09,0.03])
    df['referral_count'] = np.random.poisson(0.8, n).clip(0, 10)
    df['account_type_primary'] = np.random.choice(
        ['Savings', 'Salary', 'Zero-Balance', 'Premium'], n, p=[0.45,0.30,0.15,0.10])

    # ── CHURN LABEL — driven by real signals ─────────────────────────────────
    # Each factor contributes to log-odds of churn
    logit = np.zeros(n)

    logit += -0.4                                           # base rate intercept

    # Satisfaction / NPS — strongest signals
    logit += -0.8 * (df['satisfaction_score'] - 3)         # low sat → churn
    logit += -0.5 * np.where(df['nps_score'] >= 9, 1,
                              np.where(df['nps_score'] <= 6, -1, 0))

    # Transaction drop
    txn_trend = df['txn_count_q4'] - df['txn_count_q1']
    logit += 0.04 * txn_trend.clip(-50, 0)                 # declining txns → churn

    # Digital disengagement
    logit += 0.015 * df['last_app_login_days_ago'].clip(0, 90)
    logit += 0.012 * df['account_inactivity_days'].clip(0, 90)

    # Tenure — early danger zone
    logit += np.where(df['tenure_years'] < 1,  0.8,
             np.where(df['tenure_years'] < 2,  0.4,
             np.where(df['tenure_years'] > 5, -0.5, 0.0)))

    # Product depth — more products = stickier
    logit += -0.35 * df['num_products']

    # Complaints
    logit += 0.5 * df['escalated_complaints'].clip(0, 3)
    logit += 0.15 * df['complaints_raised_12m']

    # Competitor awareness
    logit += 0.7 * df['competitor_awareness']

    # Retention offer
    logit += -0.9 * df['retention_offer_accepted']

    # Credit stress
    logit += 0.4 * (df['credit_utilization'] > 0.7).astype(int)
    logit += 0.3 * df['missed_emi_count'].clip(0, 3)

    # Age — younger customers more likely to churn
    logit += -0.02 * (df['age'] - 30).clip(-15, 30)

    # Min balance breaches
    logit += 0.15 * df['min_balance_breaches']

    # Primary bank → sticky
    logit += -0.5 * df['primary_bank_flag']

    # Add noise
    logit += np.random.normal(0, 0.3, n)

    churn_prob = sigmoid(logit)
    df['churn'] = (np.random.random(n) < churn_prob).astype(int)

    actual_rate = df['churn'].mean()
    print(f'Generated {n} customers. Churn rate: {actual_rate:.1%} (target ~16.1%)')

    return df


# Generate data
df = generate_banking_dataset(N_TOTAL)

# Verify column count
print(f'Total columns (incl. customer_id, churn): {df.shape[1]}')
print(f'Feature columns: {df.shape[1] - 2}')  # exclude id + target

# Train / test split — stratified
train_df, test_df = train_test_split(df, test_size=2026, random_state=RANDOM_STATE,
                                      stratify=df['churn'])

print(f'\nTrain: {train_df.shape}  |  churn rate: {train_df["churn"].mean():.1%}')
print(f'Test : {test_df.shape}   |  churn rate: {test_df["churn"].mean():.1%}')

# Save — test has no churn label (as in real hackathon)
train_df.to_csv('/home/claude/train.csv', index=False)
test_df.drop(columns=['churn']).to_csv('/home/claude/test.csv', index=False)
# Save test ground truth separately (for evaluation)
test_df[['customer_id','churn']].to_csv('/home/claude/test_labels.csv', index=False)

print('\nFiles saved:')
print('  train.csv         — 8,101 rows, includes churn label')
print('  test.csv          — 2,026 rows, no churn label')
print('  test_labels.csv   — ground truth for final evaluation')
