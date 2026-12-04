import pandas as pd
import os
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
import joblib

# --- Import my functions ---
import sys

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.getcwd(), "../../../")
)
sys.path.append(PROJECT_ROOT)

from Code.Utils.dataset.regression.prepare_Xy import prepare_Xy


# 1. Load train set & test set

df_train = pd.read_csv('../00_Dataset/01_Output/df_train.csv')
df_test = pd.read_csv('../00_Dataset/01_Output/df_test.csv')


# 2. Prepare X, y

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
    'y': 'DeltaG',
    'group': 'cluster'
}

X_train, y_train, groups_train, feature_names = prepare_Xy(
    df=df_train,
    df_cols=df_cols,
    fp_generator=fp_generator
)

X_test, y_test, groups_test, _ = prepare_Xy(
    df=df_test,
    df_cols=df_cols,
    fp_generator=fp_generator
)


# 3. Train model

# --- Prepare cross-validation splits ---
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

cv_train = list(
    sgkf.split(
        X_train,
        y=df_train['Host'],
        groups=groups_train
    )
)

# --- regression model ---
model = RandomForestRegressor(random_state=42)

# --- parameter settings ---
param_grid = {
    'n_estimators': [300, 400, 500, 600, 700],
    'max_depth': [None, 5, 10, 15, 20],
    'min_samples_leaf': [1, 2, 5]
}

# --- grid search ---
grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=cv_train,
    scoring='neg_root_mean_squared_error'
)

grid_search.fit(X_train, y_train)

# --- Check result of grid search ---
print('Best parameters:')
print(grid_search.best_params_)

print('\nBest CV RMSE:')
print(-grid_search.best_score_)


# 4. Save best model

best_model = grid_search.best_estimator_

output_dir = '00_Output'
os.makedirs(output_dir, exist_ok=True)

joblib.dump(
    best_model,
    os.path.join(output_dir, 'best_model.joblib')
)


# 5. Predict DeltaG on the test set

predicted_values = best_model.predict(X_test)

# --- Add predicted values to test dataframe ---
df_test['DeltaG_predicted'] = predicted_values

# --- Save test predictions ---
df_test.to_csv(
    os.path.join(output_dir, 'df_test_plus_predictions.csv'),
    index=False
)