import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')           
import matplotlib.pyplot as plt

from sklearn.linear_model     import Ridge
from sklearn.preprocessing    import PolynomialFeatures, StandardScaler
from sklearn.model_selection  import train_test_split, KFold, cross_val_score
from sklearn.metrics          import mean_squared_error, r2_score
from sklearn.pipeline         import Pipeline

 
# 1. LOAD DATA

df_train = pd.read_csv("train.csv")
df_test  = pd.read_csv("test.csv")
print(f"Train: {df_train.shape}  |  Test: {df_test.shape}")


 
# 2. FEATURE ENGINEERING
 
def engineer_features(df):
    df = df.copy()

    # Bathroom score (full bath counts more than half bath)
    df['TotalBathrooms'] = (df['FullBath']
                            + 0.5 * df['HalfBath']
                            + df['BsmtFullBath'].fillna(0)
                            + 0.5 * df['BsmtHalfBath'].fillna(0))

    # Total finished area (basement + above grade)
    df['TotalSF']     = df['TotalBsmtSF'].fillna(0) + df['GrLivArea']

    # How old is the house at time of sale?
    df['HouseAge']    = df['YrSold'] - df['YearBuilt']

    # Quality x Condition interaction
    df['QualScore']   = df['OverallQual'] * df['OverallCond']

    # Garage capacity x area interaction
    df['GarageScore'] = df['GarageCars'].fillna(0) * df['GarageArea'].fillna(0)

    return df

df_train = engineer_features(df_train)
df_test  = engineer_features(df_test)

FEATURES = [
    'GrLivArea',        # above-grade living area (sq ft)
    'BedroomAbvGr',     # bedrooms above grade
    'TotalBathrooms',   # engineered: weighted bathroom count
    'TotalSF',          # engineered: total finished sq ft
    'OverallQual',      # overall material & finish quality (1-10)
    'HouseAge',         # engineered: age at sale
    'QualScore',        # engineered: quality x condition
    'GarageScore',      # engineered: garage capacity x area
]

X = df_train[FEATURES].fillna(df_train[FEATURES].median())
y = np.log1p(df_train['SalePrice'])   # log transform — undone later with expm1

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train samples: {len(X_train)}  |  Val samples: {len(X_val)}\n")


 
# 3. ITERATIVE TRAINING
 
alphas = [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000]

history = []   

print(f"{'Alpha':>10}  {'Train R2':>10}  {'Val R2':>10}  {'Val RMSE':>12}  Status")
print("-" * 65)

best_val_r2 = -np.inf
best_alpha  = None
best_model  = None
patience    = 3          # stop if val R2 hasn't improved for 3 consecutive steps
no_improve  = 0

for alpha in alphas:
    model = Pipeline([
        ('poly',   PolynomialFeatures(degree=2, include_bias=False)),
        ('scaler', StandardScaler()),
        ('ridge',  Ridge(alpha=alpha))
    ])
    model.fit(X_train, y_train)

    train_r2 = r2_score(y_train, model.predict(X_train))
    val_r2   = r2_score(y_val,   model.predict(X_val))
    val_rmse = np.sqrt(mean_squared_error(
                    np.expm1(y_val),
                    np.expm1(model.predict(X_val))
               ))

    history.append((alpha, train_r2, val_r2, val_rmse))

    # Determine status label for the console
    if val_r2 > best_val_r2:
        status      = "best so far"
        best_val_r2 = val_r2
        best_alpha  = alpha
        best_model  = model
        no_improve  = 0
    else:
        no_improve += 1
        gap = train_r2 - val_r2
        status = f"overfitting gap={gap:.4f}" if gap > 0.01 else "slight drop"

    print(f"{alpha:>10}  {train_r2:>10.4f}  {val_r2:>10.4f}  ${val_rmse:>10,.0f}  {status}")

    # Early stop: if val score hasn't improved for `patience` consecutive steps
    if no_improve >= patience:
        print(f"\nEarly stop at alpha={alpha}: val R2 hasn't improved for {patience} steps.")
        break

print(f"\nBest alpha = {best_alpha}  |  Best val R2 = {best_val_r2:.4f}\n")


 
# 4. CROSS-VALIDATION ON BEST MODEL (more reliable score estimate)
 
kf = KFold(n_splits=5, shuffle=True, random_state=42)

cv_model = Pipeline([
    ('poly',   PolynomialFeatures(degree=2, include_bias=False)),
    ('scaler', StandardScaler()),
    ('ridge',  Ridge(alpha=best_alpha))
])
cv_scores = cross_val_score(cv_model, X, y, cv=kf, scoring='r2')
print(f"5-Fold CV R2 scores : {cv_scores.round(4)}")
print(f"Mean CV R2          : {cv_scores.mean():.4f}  +/-  {cv_scores.std():.4f}\n")


 
# 5. DIAGNOSTIC PLOTS
 
hist_df = pd.DataFrame(history, columns=['alpha', 'train_r2', 'val_r2', 'val_rmse'])

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Ridge Regression - Iterative Training Analysis', fontsize=14)

# (a) Learning curve: train vs val R2 across alphas
axes[0].plot(range(len(hist_df)), hist_df['train_r2'], 'o-', label='Train R2', color='steelblue')
axes[0].plot(range(len(hist_df)), hist_df['val_r2'],   's-', label='Val R2',   color='orange')
best_idx = hist_df[hist_df['alpha'] == best_alpha].index[0]
axes[0].axvline(best_idx, color='red', linestyle='--', lw=1.5, label=f'Best alpha={best_alpha}')
axes[0].set_xticks(range(len(hist_df)))
axes[0].set_xticklabels([str(a) for a in hist_df['alpha']], rotation=45, ha='right', fontsize=8)
axes[0].set_xlabel('Alpha (regularisation strength)')
axes[0].set_ylabel('R2 Score')
axes[0].set_title('Train vs Val R2 (Learning Curve)')
axes[0].legend()

# (b) Actual vs Predicted (best model on val set)
y_pred_val  = best_model.predict(X_val)
y_actual    = np.expm1(y_val)
y_predicted = np.expm1(y_pred_val)
axes[1].scatter(y_actual, y_predicted, alpha=0.4, color='steelblue', edgecolors='k', linewidths=0.3)
mn, mx = y_actual.min(), y_actual.max()
axes[1].plot([mn, mx], [mn, mx], 'r--', lw=1.5, label='Perfect Prediction')
axes[1].set_xlabel('Actual Price ($)'); axes[1].set_ylabel('Predicted Price ($)')
axes[1].set_title('Actual vs Predicted')
axes[1].legend()

# (c) Residual plot
residuals = y_actual - y_predicted
axes[2].scatter(y_predicted, residuals, alpha=0.4, color='orange', edgecolors='k', linewidths=0.3)
axes[2].axhline(0, color='red', linestyle='--', lw=1.5)
axes[2].set_xlabel('Predicted Price ($)'); axes[2].set_ylabel('Residual ($)')
axes[2].set_title('Residual Plot')

plt.tight_layout()
import os
save_dir = os.path.dirname(os.path.abspath(__file__))
plt.savefig(os.path.join(save_dir, 'linear_regression_plots.png'), dpi=120, bbox_inches='tight')
print("Plot saved -> linear_regression_plots.png")


 
# 6. GENERATE SUBMISSION
 
X_test_final   = df_test[FEATURES].fillna(df_test[FEATURES].median())
test_log_preds = best_model.predict(X_test_final)
test_preds     = np.expm1(test_log_preds)   # undo log transform

submission = pd.DataFrame({'Id': df_test['Id'], 'SalePrice': test_preds})
submission.to_csv(os.path.join(save_dir, 'submission_lr.csv'), index=False)
print(f"Submission saved -> submission_lr.csv  ({len(submission)} rows)")
print(submission.head())


 
# 7. PREDICT ON CUSTOM INPUT
 
def predict_price(sqft, bedrooms, bathrooms, overall_qual=7, house_age=20):

    total_sf     = sqft * 1.2          # rough estimate: basement approx 20% extra
    qual_score   = overall_qual * 6    # assuming OverallCond approx 6 (average)
    garage_score = 2 * 480             # typical: 2-car, 480 sq ft garage

    row = pd.DataFrame([[sqft, bedrooms, bathrooms,
                         total_sf, overall_qual, house_age,
                         qual_score, garage_score]],
                       columns=FEATURES)
    price = np.expm1(best_model.predict(row)[0])
    print(f"  {sqft} sqft | {bedrooms} bed | {bathrooms} bath "
          f"| qual={overall_qual} | age={house_age}yr  ->  ${price:,.0f}")
    return price

print("\nSample predictions:")
predict_price(2000, 3, 2.0)
predict_price(3000, 4, 3.0, overall_qual=8, house_age=10)
predict_price(1200, 2, 1.5, overall_qual=5, house_age=40)