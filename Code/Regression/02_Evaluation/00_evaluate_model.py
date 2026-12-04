import pandas as pd
import os
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


# 0. Save

output_dir = '00_Output'
os.makedirs(output_dir, exist_ok=True)


# 1. Load test result

test_result = pd.read_csv('../01_Model/00_Output/df_test_plus_predictions.csv')


# 2. Calculate metrics

# --- total ---
y_true = test_result['DeltaG']
y_pred = test_result['DeltaG_predicted']

r2 = r2_score(y_true, y_pred)
mae = mean_absolute_error(y_true, y_pred)
rmse = mean_squared_error(y_true, y_pred) ** 0.5
spearman = test_result[
    ['DeltaG', 'DeltaG_predicted']
].corr(method='spearman').loc[
    'DeltaG', 'DeltaG_predicted'
]

metrics = [{
    'Host': 'Total',
    'N': len(test_result),
    'R2': r2,
    'MAE': mae,
    'RMSE': rmse,
    'Spearman': spearman
}]

# --- host-specific ---
for host, df in test_result.groupby('Host'):

    y_true = df['DeltaG']
    y_pred = df['DeltaG_predicted']

    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    spearman = df[
        ['DeltaG', 'DeltaG_predicted']
    ].corr(method='spearman').loc[
        'DeltaG', 'DeltaG_predicted'
    ]

    metrics.append({
        'Host': host,
        'N': len(df),
        'R2': r2,
        'MAE': mae,
        'RMSE': rmse,
        'Spearman': spearman
    })

metrics = pd.DataFrame(metrics)
metrics.to_csv(os.path.join(output_dir, 'metrics.csv'), index=False)

print(metrics.to_string(index=False))