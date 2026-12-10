# Medical Insurance Cost Prediction

An end-to-end, beginner-friendly machine learning project that explores what drives medical insurance costs and predicts a person's yearly charges using **Linear Regression**, **Decision Tree** and **Random Forest** regression models.

> **Educational prototype.** This project demonstrates data analysis and machine learning skills. It is **not** a production insurance pricing system.

---

## 1. Project overview

The project follows a complete data-science workflow on the public *Medical Cost Personal Dataset*:

1. Data loading and quality checks
2. Exploratory Data Analysis (EDA) with business insights
3. Leak-free preprocessing using a Scikit-learn `Pipeline` and `ColumnTransformer`
4. Training and comparing three regression models
5. Evaluation with MAE, MSE, RMSE and R², overfitting checks and 5-fold cross-validation
6. Predictions for new individuals
7. Business insights, limitations and future improvements

All work is in one fully executed notebook: [`notebooks/insurance_cost_prediction.ipynb`](notebooks/insurance_cost_prediction.ipynb).

## 2. Problem statement

Insurance companies need to estimate how much a customer is likely to cost in medical expenses. **Given a person's age, sex, BMI, number of children, smoking status and region, can we predict their yearly medical insurance charges, and which factors matter most?**

This is a **supervised regression** problem: the target (`charges`) is a continuous dollar amount.

## 3. Dataset

- **Source:** [Medical Cost Personal Dataset on Kaggle](https://www.kaggle.com/datasets/mirichoi0218/insurance). The dataset originates from the book *Machine Learning with R* (Brett Lantz). The copy in `data/insurance.csv` was downloaded from the book's [public data repository](https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv).
- **Size:** 1,338 rows × 7 columns, no missing values, 1 exact duplicate row (removed → 1,337 rows).

| Column | Description | Type |
|---|---|---|
| `age` | Age of primary beneficiary (18–64) | Numerical |
| `sex` | female / male | Categorical |
| `bmi` | Body Mass Index (kg/m²) | Numerical |
| `children` | Number of dependents covered (0–5) | Numerical |
| `smoker` | yes / no | Categorical |
| `region` | northeast, northwest, southeast, southwest (US) | Categorical |
| `charges` | **Target**: yearly medical costs billed by insurance (USD) | Numerical |

**Manual download (if `data/insurance.csv` is missing):** download `insurance.csv` from the Kaggle link above and place it in the `data/` folder.

## 4. Technologies used

Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn · Jupyter Notebook

## 5. Implementation workflow

```text
insurance.csv
   │
   ├─► Data quality checks (shape, dtypes, missing values, duplicates)
   ├─► EDA (distribution, age/BMI, smoker, region, correlation, outliers)
   │
   ├─► Preprocessing
   │     • drop 1 duplicate row
   │     • X = 6 features, y = charges
   │     • train_test_split 80/20, random_state=42
   │     • ColumnTransformer: OneHotEncoder(drop="first") on sex/smoker/region,
   │       numerical columns passed through
   │
   ├─► Pipeline(preprocessor → model) × 3
   │     • LinearRegression()
   │     • DecisionTreeRegressor(max_depth=5)
   │     • RandomForestRegressor(n_estimators=100, max_depth=5)
   │
   ├─► Evaluation: MAE, MSE, RMSE, R² (train & test) + 5-fold CV on training data
   └─► Best model → predictions for new people
```

## 6. Exploratory data analysis: key findings

| Finding | Evidence |
|---|---|
| Charges are strongly right-skewed | Mean \$13,270 vs median \$9,382; skewness 1.52 |
| **Smoking is the biggest cost driver** | Smokers average \$32,050 vs \$8,434 for non-smokers (**≈ 3.8×**); correlation (smoker as 1/0) = 0.79 |
| BMI matters mostly **for smokers** | Smokers with BMI ≥ 30 average \$41,558 vs \$21,363 below 30; non-smokers: \$8,843 vs \$7,977 |
| Age raises costs steadily | Correlation with charges 0.30, with three parallel cost bands visible by age |
| Region has a small effect | Southeast highest (\$14,735) but also has the highest smoker share (25.0%) and average BMI (33.4) |
| Outliers are real, not errors | 139 charge outliers (> \$34,489), 97.8% of them smokers, so they were kept |

| | |
|---|---|
| ![Charges distribution](results/visualizations/01_charges_distribution.png) | ![Smoker vs charges](results/visualizations/03_smoker_vs_charges.png) |
| ![Age and BMI vs charges](results/visualizations/02_age_bmi_vs_charges.png) | ![Correlation heatmap](results/visualizations/05_correlation_heatmap.png) |

Other charts are in [`results/visualizations/`](results/visualizations/): average charges by region and outlier boxplots.

## 7. Model evaluation results

Actual results on the held-out **test set (268 people)**, with 5-fold cross-validation on the training set. The full table, including training metrics, is in [`results/model_comparison.csv`](results/model_comparison.csv).

| Model | MAE (\$) | MSE (\$²) | RMSE (\$) | Test R² | Train R² | CV R² (mean ± std) |
|---|---|---|---|---|---|---|
| Linear Regression | 4,177 | 35,478,021 | 5,956 | 0.8069 | 0.7299 | 0.723 ± 0.028 |
| Decision Tree (max_depth=5) | 2,657 | 19,461,664 | 4,412 | 0.8941 | 0.8669 | 0.829 ± 0.035 |
| **Random Forest (100 trees, max_depth=5)** | **2,420** | **18,062,409** | **4,250** | **0.9017** | 0.8788 | **0.840 ± 0.029** |

**Best model: Random Forest Regressor.** It is best on every test metric and in cross-validation.

- **Why the tree models beat Linear Regression:** the effect of BMI depends on smoking status (an *interaction*). Linear Regression adds one fixed smoker effect (≈ +\$23,078) for everyone, so it over-predicts lean smokers and under-predicts obese smokers. Trees learn "smoker → then BMI" splits directly.
- **Why Random Forest beats the single tree:** averaging 100 trees trained on bootstrap samples gives smoother, more stable predictions.
- **Overfitting:** with `max_depth=5` the train/test gaps are small. For comparison, an *unlimited* decision tree scores train R² = 1.000 but test R² = 0.819, which is classic overfitting.
- **Honest note:** test R² is slightly *higher* than train R² for all models because this test split contains more smokers (22.4% vs 20.0%), so charges vary more. Cross-validated R² (≈ 0.84 for Random Forest) is the more conservative estimate.
- **Where the models fail:** some non-smokers have very high charges that the six features cannot explain. Random Forest under-predicts 17 of 268 test people by more than \$10,000.

| | |
|---|---|
| ![Model comparison](results/visualizations/07_model_performance_comparison.png) | ![Feature importance](results/visualizations/10_feature_importance.png) |

![Actual vs predicted](results/visualizations/08_actual_vs_predicted.png)
![Residuals](results/visualizations/09_residual_distribution.png)

**Random Forest feature importance:** smoker 67.9% · BMI 18.2% · age 12.2% · children 1.4% · region and sex ≈ 0.1% each.

### Sample predictions (Random Forest)

| Person | Profile | Predicted yearly charges |
|---|---|---|
| A | 25, female, BMI 22, 0 children, non-smoker, northwest | \$4,801 |
| B | Same as A but **smoker** | \$16,526 |
| C | 45, male, BMI 27.5, 2 children, non-smoker, southeast | \$9,041 |
| D | 45, male, **BMI 34**, 2 children, **smoker**, southeast | \$42,750 |
| E | 60, female, BMI 31, 1 child, non-smoker, northeast | \$15,790 |

## 8. Business insights

1. **Smoking status dominates cost.** Smoking-cessation programmes are a high-value lever for insurers and employers.
2. **Smoking × obesity is the highest-risk segment.** Obese smokers average ≈ \$41,558 a year, about 5× the cost of a non-smoker.
3. **Age adds a predictable cost.** Linear Regression estimates ≈ \$248 per additional year, holding other factors constant.
4. **Sex, region and number of children add little predictive value.** Regional differences are explained mostly by differences in smoking and BMI.
5. **Applications:** risk segmentation to support pricing, targeted wellness programmes, claims budgeting, and flagging unexpectedly high-cost members for care management.

## 9. Project structure

```text
Medical-Insurance-Cost-Prediction/
├── data/
│   └── insurance.csv
├── notebooks/
│   └── insurance_cost_prediction.ipynb   # fully executed notebook
├── results/
│   ├── visualizations/                   # 10 saved charts (PNG)
│   └── model_comparison.csv              # actual train/test metrics
├── README.md
├── INTERVIEW_PREPARATION.md
├── requirements.txt
└── .gitignore
```

## 10. Installation and execution

```bash
# 1. Go to the project folder
cd Medical-Insurance-Cost-Prediction

# 2. (Optional) create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Open the notebook and run all cells
jupyter notebook notebooks/insurance_cost_prediction.ipynb

#    ...or execute it end-to-end from the command line
jupyter nbconvert --to notebook --execute --inplace notebooks/insurance_cost_prediction.ipynb
```

Running the notebook regenerates every chart in `results/visualizations/` and `results/model_comparison.csv`. Results are reproducible because `random_state=42` is used everywhere.

## 11. Limitations and future improvements

**Limitations**
- Small dataset (1,338 rows, 6 features) with no medical history, diagnoses or claims data.
- Widely believed to be simulated from US demographic statistics; it may not reflect a real insurer's population or current prices.
- Covers ages 18–64 only, and Random Forest cannot predict beyond the range of charges seen in training.
- Results come from one train/test split (complemented by 5-fold cross-validation).
- Real insurance pricing is regulated, and using attributes such as sex may not be permitted. Fairness and compliance review would be required.

**Future improvements**
- Add a `smoker × bmi` interaction feature or a log-transformed target for Linear Regression.
- Try gradient boosting and systematic cross-validated hyperparameter tuning.
- Add richer features (medical/claims history) and prediction intervals.

---

*Disclaimer: this model is an educational prototype and must not be used for real insurance pricing or coverage decisions.*
