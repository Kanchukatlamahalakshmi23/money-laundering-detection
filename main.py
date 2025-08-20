# main.py

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# --- 1. Load the Data ---
# In a real project, you would load your transaction data from a CSV file.
# For this example, let's create a sample DataFrame.
data = {
    'account_id': ['A1', 'A2', 'A1', 'A3', 'A2', 'A1', 'A4', 'A3', 'A1', 'A4'],
    'transaction_amount': [100.50, 250.00, 8000.00, 300.75, 150.25, 50.00, 95000.00, 450.00, 120.00, 100.00],
    'is_international': [0, 0, 1, 0, 0, 0, 1, 0, 0, 0], # 1 for True, 0 for False
    'transactions_in_last_24h': [2, 1, 8, 3, 2, 5, 1, 4, 6, 1]
}
df = pd.DataFrame(data)

print("--- Original Transaction Data ---")
print(df)


# --- 2. Feature Engineering ---
# We'll group data by account to analyze each account's overall behavior.
# This creates features like the average transaction amount and total number of transactions.
account_features = df.groupby('account_id').agg(
    avg_transaction_amount=('transaction_amount', 'mean'),
    total_transactions=('account_id', 'count'),
    max_transaction_amount=('transaction_amount', 'max'),
    international_transactions=('is_international', 'sum')
).reset_index()

print("\n--- Features per Account ---")
print(account_features)


# --- 3. Data Preparation for Model ---
# Machine learning models need numerical data. We'll use the engineered features.
# We also scale the data to ensure all features are treated equally by the model.
features_for_model = account_features.drop('account_id', axis=1)

# Scale features
scaler = StandardScaler()
scaled_features = scaler.fit_transform(features_for_model)


# --- 4. Train the Anomaly Detection Model ---
# We use Isolation Forest. It works by "isolating" outliers in the data.
# The 'contamination' parameter is an estimate of the percentage of anomalies in the data.
model = IsolationForest(n_estimators=100, contamination=0.1, random_state=42)
model.fit(scaled_features)

# Get predictions. The model returns -1 for anomalies and 1 for normal data points.
predictions = model.predict(scaled_features)
account_features['is_anomaly'] = predictions


# --- 5. Identify and Display Suspicious Accounts ---
print("\n--- Model Predictions (1 = Normal, -1 = Anomaly) ---")
print(account_features)

# Filter the DataFrame to show only the accounts flagged as anomalies.
suspicious_accounts = account_features[account_features['is_anomaly'] == -1]

print("\n--- 🚨 Suspicious Accounts Identified 🚨 ---")
if not suspicious_accounts.empty:
    print(suspicious_accounts)
else:
    print("No suspicious accounts were detected with the current model settings.")
