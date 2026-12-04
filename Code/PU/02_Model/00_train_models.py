import pandas as pd
import os
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.calibration import CalibratedClassifierCV
import joblib

# --- Import my functions ---
import sys

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.getcwd(), "../../../")
)
sys.path.append(PROJECT_ROOT)

from Code.Utils.dataset.pu.prepare_Xy import prepare_Xy


# 1. Load datasets

# --- train set ---
pu_total_train = pd.read_csv(
    '../00_Baseline_and_Filtered/01_Output/pu_total_train.gz',
    compression='gzip'
)
pu_filtered_train = pd.read_csv(
    '../00_Baseline_and_Filtered/03_Output/pu_filtered_train.gz',
    compression='gzip'
)
pu_expanded_train = pd.read_csv(
    '../01_Expanded/Expanded/pu_expanded_train.gz',
    compression='gzip'
)

# --- test set ---
pu_total_test = pd.read_csv(
    '../00_Baseline_and_Filtered/01_Output/pu_total_test.gz',
    compression='gzip'
)


# 2. Prepare feature matrices & labels

fp_generator = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    countSimulation=False,
    includeChirality=True,
    useBondTypes=True,
    fpSize=2048
)

# --- PU total train, PU filtered train & PU total test ---
df_cols = {
    'host': 'StandardSMILES_Host',
    'guest': 'StandardSMILES',
    'y': 'label',
    'class': 'class',
    'group': 'cluster'
}

X_total, y_total, classes_total, groups_total, feature_names = prepare_Xy(
    df=pu_total_train,
    df_cols=df_cols,
    fp_generator=fp_generator
)

X_filtered, y_filtered, classes_filtered, groups_filtered, _ = prepare_Xy(
    df=pu_filtered_train,
    df_cols=df_cols,
    fp_generator=fp_generator
)

X_test, y_test, classes_test, groups_test, _ = prepare_Xy(
    df=pu_total_test,
    df_cols=df_cols,
    fp_generator=fp_generator
)

# --- P expanded & U remaining ---
df_new_cols = {
    'host': 'StandardSMILES_Host',
    'guest': 'StandardSMILES',
    'y': 'new_label',
    'class': 'new_class',
    'group': 'cluster'
}

X_expanded, y_expanded, classes_expanded, groups_expanded, _ = prepare_Xy(
    df=pu_expanded_train,
    df_cols=df_new_cols,
    fp_generator=fp_generator
)


# 3. Train models

# --- Prepare cross-validation splits ---
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

cv_total = list(
    sgkf.split(
        X_total,
        classes_total,
        groups_total
    )
)
cv_filtered = list(
    sgkf.split(
        X_filtered,
        classes_filtered,
        groups_filtered
    )
)
cv_expanded = list(
    sgkf.split(
        X_expanded,
        classes_expanded,
        groups_expanded
    )
)

# --- Train calibrated Random Forest models ---
rf_baseline = RandomForestClassifier(n_estimators=700, random_state=42)
rf_filtered = RandomForestClassifier(n_estimators=700, random_state=42)
rf_expanded = RandomForestClassifier(n_estimators=700, random_state=42)

cal_rf_baseline = CalibratedClassifierCV(
    estimator=rf_baseline,
    method='sigmoid',
    cv=cv_total
)
cal_rf_filtered = CalibratedClassifierCV(
    estimator=rf_filtered,
    method='sigmoid',
    cv=cv_filtered
)
cal_rf_expanded = CalibratedClassifierCV(
    estimator=rf_expanded,
    method='sigmoid',
    cv=cv_expanded
)

cal_rf_baseline.fit(X_total, y_total)
cal_rf_filtered.fit(X_filtered, y_filtered)
cal_rf_expanded.fit(X_expanded, y_expanded)


# 4. Save models

output_dir = '00_Output'
os.makedirs(output_dir, exist_ok=True)

joblib.dump(
    cal_rf_baseline,
    os.path.join(output_dir, 'cal_rf_baseline.joblib')
)
joblib.dump(
    cal_rf_filtered,
    os.path.join(output_dir, 'cal_rf_filtered.joblib')
)
joblib.dump(
    cal_rf_expanded,
    os.path.join(output_dir, 'cal_rf_expanded.joblib')
)


# 5. Predict positive-class scores on test set

score_baseline = cal_rf_baseline.predict_proba(X_test)[:, 1]
score_filtered = cal_rf_filtered.predict_proba(X_test)[:, 1]
score_expanded = cal_rf_expanded.predict_proba(X_test)[:, 1]

# --- Add scores to test dataframe ---
pu_total_test['score_baseline'] = score_baseline
pu_total_test['score_filtered'] = score_filtered
pu_total_test['score_expanded'] = score_expanded

# --- Save test predictions ---
pu_total_test.to_csv(
    os.path.join(output_dir, 'pu_total_test_plus_score.gz'),
    index=False,
    compression='gzip'
)