import pandas as pd
import os


# 0. Save

output_dir = '02_Output'
os.makedirs(output_dir, exist_ok=True)


# 1. Load test result

test_result = pd.read_csv(
    './00_Output/pu_total_test_plus_score.gz',
    compression='gzip'
)


# 2. Calculate Ratio@k & Coverage@k for total and each host

# --- models ---
models = {
    'Baseline': 'score_baseline',
    'Filtered': 'score_filtered',
    'Expanded': 'score_expanded'
}

# --- top-k % list ---
k_list = [0.5, 1, 5, 10]

# --- number of known positives in test set ---
n_known_positives_total = (test_result['label'] == 1).sum()

n_known_positives_per_host = {}
for host in ['alpha-cyclodextrin', 'beta-cyclodextrin', 'gamma-cyclodextrin']:
    n_known_positives_per_host[host] = (
        (test_result['label'] == 1)
        &
        (test_result['Host'] == host)
    ).sum()

# --- results ---
results_total = []
results_host = []

for name, col in models.items():

    # --- total ---
    df_sorted = test_result.sort_values(col, ascending=False)

    for k in k_list:

        # --- number of pairs in top-k % ---
        n_top_k = round(len(test_result) * k / 100)

        # --- number of known positive pairs in top-k % ---
        n_known_positives_at_k = (
            df_sorted.head(n_top_k)['label'] == 1
        ).sum()

        # --- Calculate ratio@k ---
        known_positive_ratio_at_k = n_known_positives_at_k / n_top_k

        # --- Calculate coverage@k ---
        known_positive_coverage_at_k = n_known_positives_at_k / n_known_positives_total

        results_total.append({
            'Model': name,
            'Top-k (%)': k,
            'Top-k Pairs': n_top_k,
            'KPRatio@k': known_positive_ratio_at_k,
            'KPCoverage@k': known_positive_coverage_at_k
        })

    # --- host-specific ---
    for host in ['alpha-cyclodextrin', 'beta-cyclodextrin', 'gamma-cyclodextrin']:

        df_host = test_result[test_result['Host'] == host]
        df_host_sorted = df_host.sort_values(col, ascending=False)

        for k in k_list:

            # --- number of pairs in top-k % within this host ---
            n_top_k_host = round(len(df_host) * k / 100)

            df_top_k_host = df_host_sorted.head(n_top_k_host)

            # --- known positives in host-specific top-k ---
            n_known_positives_at_k_host = (df_top_k_host['label'] == 1).sum()

            # --- host-specific Ratio@k ---
            known_positive_ratio_at_k_host = (
                n_known_positives_at_k_host
                / n_top_k_host
                if n_top_k_host > 0
                else 0
            )

            # --- host-specific Coverage@k ---
            known_positive_coverage_at_k_host = (
                n_known_positives_at_k_host
                / n_known_positives_per_host[host]
            )

            results_host.append({
                'Model': name,
                'Host': host,
                'Top-k (%)': k,
                'Top-k Host Pairs': n_top_k_host,
                'KPRatio@k': known_positive_ratio_at_k_host,
                'KPCoverage@k': known_positive_coverage_at_k_host
            })



results_total= pd.DataFrame(data=results_total)
results_host = pd.DataFrame(results_host)

results_total.to_csv(os.path.join(output_dir, 'results_total.csv'), index=False)
results_host.to_csv(os.path.join(output_dir, 'results_host-specific.csv'), index=False)