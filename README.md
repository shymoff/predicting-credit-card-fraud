# Predicting Credit Card Fraud

My solution to the Kaggle competition [Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11): binary classification of whether a card transaction is fraudulent (`is_fraud`). The evaluation metric is ROC AUC.

**Result: top 35% on the private leaderboard (out of ~3,800 teams).**

## Data

- ~700k transactions in the training set, no missing values
- heavily imbalanced target: only **1.67%** of transactions are fraud
- numeric features (amount, account balance, distance from home, hours since last transaction, `velocity_score`, `merchant_risk_score`, customer and card age, etc.), categorical features (`merchant_category`, `card_type`, `auth_method`, `channel`, `device_type`) and boolean flags

## Approach

### 1. EDA
Distributions of numeric features (histograms, boxplots), correlation matrix, target distribution.

### 2. Feature engineering: digit features
Playground Series data is generated synthetically from an original dataset, so the digits of the numbers carry artifacts of the generator. For each float feature I build:
- the integer part and the integer part divided by 10
- the tenths digit and the cents (hundredths) part
- the leading significant digit

### 3. Target encoding
All features (numeric, boolean, categorical and digit features) get smoothed target encoding. To avoid leakage, the encoding is computed with **nested CV** (5 inner folds inside each outer fold) and averaged over 3 seeds.

### 4. Models (5-fold Stratified CV)
- **CatBoost** (GPU): shallow trees (`depth=4`, `Depthwise`), categorical and digit features passed as native categories, plus the target-encoded columns
- **RealMLP** from [`pytabkit`](https://github.com/dholzmueller/pytabkit): numeric features plus logits of the target encodings as input, averaged over 3 seeds

| Model    | OOF AUC |
|----------|---------|
| CatBoost | 0.94861 |
| RealMLP  | 0.94966 |

### 5. Ensembling
I compare two ways of combining predictions and keep the better one on OOF:
- **A:** weighted rank average (weight chosen by grid search) → AUC 0.94987
- **B:** logistic regression stacking on rank logits, evaluated with a separate CV split → AUC **0.94989** (used for the submission)

The blend beats CatBoost alone in every one of the 5 folds.

## Running

The notebook [`predicting-credit-card-fraud.ipynb`](predicting-credit-card-fraud.ipynb) is set up for Kaggle (data paths under `/kaggle/input/...`) and needs a GPU, since both CatBoost and RealMLP train on CUDA.

Libraries: `numpy`, `pandas`, `scikit-learn`, `scipy`, `catboost`, `pytabkit`, `matplotlib`, `seaborn`.

To run it locally, download the data from Kaggle and change the paths in the data-loading cell.
