import pandas as pd


# 1. Load test result

test_result = pd.read_csv(
    '../02_Model/00_Output/pu_total_test_plus_score.gz',
    compression='gzip'
)


# 2. Calculate Spearman's rank correlation coefficient

# --- total ---
print('-' * 70)
print('[Spearmanr: Total]')
print(
    test_result[
        ['score_baseline', 'score_filtered', 'score_expanded']
    ].corr(method='spearman')
)
print('-' * 70)

# --- known positive & unlabeled only ---
p_result = test_result[test_result['label'] == 1]
u_result = test_result[test_result['label'] == 0]

print('-' * 70)
print('[Spearmanr: Known Positive Only]')
print(
    p_result[
        ['score_baseline', 'score_filtered', 'score_expanded']
    ].corr(method='spearman')
)
print()
print('[Spearmanr: Unlabeled Only]')
print(
    u_result[
        ['score_baseline', 'score_filtered', 'score_expanded']
    ].corr(method='spearman')
)
print('-' * 70)

# --- each host only ---
print('-' * 70)

for host in ['alpha-cyclodextrin', 'beta-cyclodextrin', 'gamma-cyclodextrin']:

    host_result = test_result[test_result['Host'] == host]

    print(f'[Spearmanr: Host = {host} Only]')
    print(
        host_result[
            ['score_baseline', 'score_filtered', 'score_expanded']
        ].corr(method='spearman')
    )
    print()

print('-' * 70)

# --- {each host, each label} only ---
print('-' * 70)

for label, name in {1: 'Known Positive', 0: 'Unlabeled'}.items():

    for host in ['alpha-cyclodextrin', 'beta-cyclodextrin', 'gamma-cyclodextrin']:

        result = test_result[
            (test_result['label'] == label)
            &
            (test_result['Host'] == host)
        ]

        print(f'[Spearmanr: Host = {host}, {name} Only]')
        print(
            result[
                ['score_baseline', 'score_filtered', 'score_expanded']
            ].corr(method='spearman')
        )
        print()

print('-' * 70)