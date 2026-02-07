# Crop Yield Prediction

A complete, end-to-end machine learning project that predicts **crop yield** (in hectograms per hectare) based on agricultural features like country, crop type, rainfall, temperature, and pesticide usage.

---

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [Dataset](#dataset)
3. [Project Structure](#project-structure)
4. [What Each File Does](#what-each-file-does)
5. [Setup Instructions](#setup-instructions)
6. [How to Run](#how-to-run)
7. [ML Pipeline — Step by Step](#ml-pipeline--step-by-step)
8. [Key ML Concepts Used](#key-ml-concepts-used)
9. [Results](#results)
10. [Limitations and Future Work](#limitations-and-future-work)
11. [Tech Stack](#tech-stack)

---

## Problem Statement

**Goal**: Given information about a crop (which country, which crop, what year, how much rainfall, pesticide usage, and average temperature), predict how much yield that crop will produce.

**Type**: This is a **regression** problem — we are predicting a continuous number (yield), not a category.

**Why this matters**: Crop yield prediction helps farmers, governments, and organizations plan food supply, allocate resources, and make better agricultural decisions.

---

## Dataset

**Source**: [Crop Yield Prediction Dataset — Kaggle](https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset)

**Origin**: The data comes from **FAO (Food and Agriculture Organization)** and the **World Bank**, covering the **10 most consumed crops** worldwide.

The Kaggle download contains 5 CSV files:

| File | What it contains |
|------|-----------------|
| `yield.csv` | Raw crop yield data by country and year |
| `rainfall.csv` | Average rainfall data by country |
| `pesticides.csv` | Pesticide usage data by country |
| `temp.csv` | Average temperature data by country |
| **`yield_df.csv`** | **Merged version of all the above (this is what we use)** |

**We only need `yield_df.csv`** — it combines all the individual files into one clean table.

### Columns in yield_df.csv

| Column Name | Type | What It Means |
|-------------|------|---------------|
| `Area` | Categorical (text) | Country or region (e.g., "India", "Brazil", "Albania") |
| `Item` | Categorical (text) | Crop type (e.g., "Wheat", "Rice, paddy", "Maize", "Potatoes") |
| `Year` | Numerical | Year of the observation (e.g., 1990, 2005, 2013) |
| `average_rain_fall_mm_per_year` | Numerical | How much rain fell that year (in millimeters) |
| `pesticides_tonnes` | Numerical | How many tonnes of pesticides were used in that country |
| `avg_temp` | Numerical | Average temperature that year (in Celsius) |
| **`hg/ha_yield`** | **Numerical (TARGET)** | **Crop yield in hectograms per hectare — this is what we predict** |

> **Unit conversion**: 1 hectogram (hg) = 0.1 kg. So 35,000 hg/ha = 3,500 kg/ha = 3.5 tonnes/ha.

### How to Add the Dataset

1. Go to the [Kaggle dataset page](https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset)
2. Click **Download** (you need a free Kaggle account)
3. Extract the ZIP file
4. Copy **`yield_df.csv`** into the `data/` folder

```
Crop-Yield/
└── data/
    └── yield_df.csv    <-- place this file here
```

---

## Project Structure

```
Crop-Yield/
├── data/                    # Dataset folder (not tracked by git)
│   └── yield_df.csv         # The dataset you download from Kaggle
├── src/                     # All source code modules
│   ├── __init__.py          # Makes src/ a Python package
│   ├── config.py            # Central configuration (paths, constants)
│   ├── data_loader.py       # Load CSV and validate it
│   ├── eda.py               # Exploratory Data Analysis (charts)
│   ├── preprocessing.py     # Clean, encode, scale, and split data
│   ├── train.py             # Train and compare ML models
│   ├── evaluate.py          # Compute metrics and generate plots
│   └── predict.py           # Make predictions on new data
├── results/                 # Generated outputs (created automatically)
│   ├── model.joblib         # Saved trained model
│   ├── preprocessor.joblib  # Saved data transformer
│   ├── metrics.txt          # Evaluation metrics as text
(plain English)
│   └── *.png                # All generated plots
├── main.py                  # Single entry point — runs everything
├── requirements.txt         # Python library dependencies
├── .gitignore               # Tells git which files to ignore
└── README.md                # This file
```

---

## What Each File Does

### `main.py` — The Orchestrator

**What**: The single entry point that runs the entire pipeline. You only need to run this file.

**How it works**: It calls the other modules in order: load → EDA → preprocess → train → evaluate → predict.

**Commands**:
- `python main.py` — Run the full pipeline
- `python main.py --eda` — Run only Exploratory Data Analysis
- `python main.py --train` — Run only training + evaluation
- `python main.py --predict` — Run an example prediction using the saved model

---

### `src/config.py` — Central Configuration

**What**: Stores all paths, column names, and training parameters in one place.

**Why it exists**: Instead of writing `"data/yield_df.csv"` in 5 different files (and having to change all 5 if the path changes), we define it once here and import it everywhere.

**What's inside**:
- `DATASET_PATH` — where to find the CSV file
- `MODEL_PATH` — where to save the trained model
- `TARGET_COLUMN` — the column we're predicting (`hg/ha_yield`)
- `CATEGORICAL_FEATURES` — text columns: `Area`, `Item`
- `NUMERICAL_FEATURES` — number columns: `Year`, `average_rain_fall_mm_per_year`, `pesticides_tonnes`, `avg_temp`
- `RANDOM_STATE = 42` — a seed number that makes results reproducible (same results every time you run)
- `TEST_SIZE = 0.2` — hold out 20% of data for testing
- `CV_FOLDS = 5` — use 5-fold cross-validation

---

### `src/data_loader.py` — Load and Validate Data

**What**: Reads the CSV file from disk, checks that it has the expected columns, and drops any unwanted index columns.

**Why separate from preprocessing**: Loading is about "does the file exist and is it the right format?" — preprocessing is about "transform the data for ML." Keeping them separate makes debugging easier.

**Key functions**:
- `load_dataset()` — Reads the CSV. If the file doesn't exist, it gives a clear error message with the Kaggle download link.
- `summarize_dataset()` — Prints shape, column types, missing values, and basic statistics so you can quickly inspect the data.

---

### `src/eda.py` — Exploratory Data Analysis

**What**: Creates visualizations (charts) to help understand the data BEFORE building any model.

**Why we do EDA**: You should never build a model blindly. EDA answers questions like:
- Is the target variable (yield) normally distributed or skewed?
- Which features seem most related to yield?
- Are there outliers or missing values?

**Plots generated** (saved to `results/`):

| Plot | Question It Answers |
|------|-------------------|
| `target_distribution.png` | What does the yield distribution look like? Is it skewed? |
| `numerical_distributions.png` | How are rainfall, temperature, pesticides, and year distributed? |
| `yield_by_crop.png` | Does yield vary by crop type? (Spoiler: yes, a lot) |
| `yield_by_top_countries.png` | Which countries have the highest yields? |
| `correlation_heatmap.png` | Which numerical features are correlated with yield? |
| `yield_over_years.png` | Has crop yield increased over time? |

---

### `src/preprocessing.py` — Data Preprocessing

**What**: Transforms raw data into a format ML models can use.

**Why this is needed**: ML models only understand numbers. Our data has text columns like `Area = "India"` and `Item = "Wheat"` — these must be converted to numbers.

**What it does step by step**:

1. **Separate features (X) and target (y)**: The target (`hg/ha_yield`) is what we predict. Everything else is input.

2. **Drop rows with missing target**: Can't train on data where we don't know the answer.

3. **Train-test split (80/20)**: 80% of data is used for training, 20% is held out for testing. This split happens BEFORE any transformation to prevent **data leakage** (the model accidentally "seeing" test data during training).

4. **Build a ColumnTransformer** that applies different transformations to different column types:
   - **Numerical columns** (Year, rainfall, pesticides, temp):
     - Fill missing values with the median (robust to outliers)
     - Scale using StandardScaler (mean=0, std=1) so no feature dominates just because it has bigger numbers
   - **Categorical columns** (Area, Item):
     - Fill missing values with the most frequent value
     - Convert using **OneHotEncoder**: turns `Item = "Potatoes"` into separate binary columns `Item_Potatoes=1`, `Item_Wheat=0`, `Item_Rice=0`, etc.

5. **Save the fitted preprocessor**: The exact same transformations must be applied to new data at prediction time, so we save the transformer to disk.

> **Why OneHotEncoding?** Because Area and Item are **nominal** categories — there's no ordering. "India" is not greater than "Albania." OneHotEncoder creates a binary column for each category, which is the correct way to handle this.

---

### `src/train.py` — Model Training

**What**: Trains multiple ML models, compares them, tunes the best ones, and picks a winner.

**3-Phase Strategy**:

**Phase 1 — Baseline Comparison**:
Trains 4 models with default settings using 5-fold cross-validation:

| Model | What It Is | Why Include It |
|-------|-----------|----------------|
| Linear Regression | Draws a straight line through the data | Baseline — if this works well, the problem is simple |
| Ridge Regression | Like Linear Regression but with a penalty to prevent overfitting | Better when there are many features (we have ~150+ after encoding) |
| Random Forest | Builds 100 decision trees and averages their predictions | Captures non-linear patterns; robust and reliable |
| Gradient Boosting | Builds trees sequentially, each one fixing the previous one's mistakes | Often the strongest model on tabular data |

**Phase 2 — Hyperparameter Tuning**:
Takes the top 2 models from Phase 1 and optimizes their settings using `RandomizedSearchCV`. This tries 20 random combinations of hyperparameters and picks the best one.

Example: For Random Forest, it tries different values of:
- `n_estimators` (number of trees): 100, 200, 300, 500
- `max_depth` (how deep each tree grows): 10, 20, 30, unlimited
- `min_samples_split` (minimum data points to split a node): 2, 5, 10
- `min_samples_leaf` (minimum data points in a leaf): 1, 2, 4

**Phase 3 — Final Selection**:
Picks the best tuned model, retrains it on the full training set, and saves it.

> **What is cross-validation?** Instead of one train/test split, the training data is split into 5 "folds." The model trains on 4 folds and tests on the 5th. This is repeated 5 times (each fold gets to be the test set once). The average score across all 5 rounds gives a more reliable estimate of model performance.

---

### `src/evaluate.py` — Model Evaluation

**What**: Measures how good the model is on the test set (data it has never seen).

**Metrics computed**:

| Metric | What It Means | Our Result |
|--------|--------------|------------|
| **MAE** (Mean Absolute Error) | "On average, predictions are off by this many hg/ha" | 3,500 hg/ha (= 0.35 tonnes/ha) |
| **RMSE** (Root Mean Squared Error) | Like MAE but punishes large errors more. If RMSE >> MAE, some predictions are very wrong | 9,467 hg/ha |
| **R²** (R-squared) | "What percentage of yield variation does the model explain?" 1.0 = perfect, 0.0 = useless | 0.9876 (98.8%) |

**Plots generated**:

| Plot | What It Shows |
|------|-------------|
| `predicted_vs_actual.png` | Scatter plot of predicted vs real yield. Points near the diagonal = good predictions. |
| `residuals.png` | Error plot. Should be randomly scattered around 0. Patterns mean the model is biased. |
| `feature_importance.png` | Which features the model relies on most. Validates the model is using sensible features. |

> **Why feature importance matters**: If a meaningless feature (like an index column) ranks high, something is wrong. In our case, `Item_Potatoes` ranks #1 because potatoes have much higher yield (400,000 hg/ha) than wheat (30,000 hg/ha) — this makes perfect real-world sense.

---

### `src/predict.py` — Prediction on New Data

**What**: Uses the saved model to predict yield for new, unseen data.

**Two ways to use it**:

1. **From a dictionary** (single prediction):
```python
from src.predict import predict_from_dict

result = predict_from_dict({
    "Area": "India",
    "Item": "Rice, paddy",
    "Year": 2013,
    "average_rain_fall_mm_per_year": 1083.0,
    "pesticides_tonnes": 36172.0,
    "avg_temp": 24.0,
})
print(f"Predicted yield: {result:.2f} hg/ha")
```

2. **From a CSV file** (batch predictions):
```python
from src.predict import predict_from_csv

predictions = predict_from_csv("new_data.csv")
```

The input must have the same columns as the training data (Area, Item, Year, average_rain_fall_mm_per_year, pesticides_tonnes, avg_temp). The saved preprocessor applies the same encoding and scaling automatically.

---

### Other Files

| File | Purpose |
|------|---------|
| `requirements.txt` | Lists all Python libraries needed. Run `pip install -r requirements.txt` to install them. |
| `.gitignore` | Tells git to ignore: `data/` (large CSV), `results/` (generated outputs), `venv/` (virtual environment), `__pycache__/` (Python cache) |
| `src/__init__.py` | Empty file that tells Python "src/ is a package" so imports like `from src.config import ...` work |

---

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/meghana101112/Crop-Yield.git
cd Crop-Yield
```

### 2. Create a virtual environment

A virtual environment keeps this project's libraries separate from your system Python.

```bash
python -m venv venv
```

### 3. Activate the virtual environment

**Windows:**
```bash
venv\Scripts\activate
```

**macOS/Linux:**
```bash
source venv/bin/activate
```

You should see `(venv)` at the start of your terminal prompt.

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

This installs: numpy, pandas, matplotlib, seaborn, scikit-learn, joblib.

### 5. Add the dataset

1. Download from [Kaggle](https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset)
2. Extract the ZIP
3. Copy `yield_df.csv` into the `data/` folder

---

## How to Run

| Command | What It Does |
|---------|-------------|
| `python main.py` | Run full pipeline: EDA + training + evaluation + prediction |
| `python main.py --eda` | Run EDA only (generates plots) |
| `python main.py --train` | Run training + evaluation only |
| `python main.py --predict` | Run an example prediction using saved model |

---

## ML Pipeline — Step by Step

```
┌──────────────┐    ┌──────────┐    ┌──────────────┐    ┌───────────┐    ┌──────────┐    ┌──────────┐
│  Load CSV    │───>│   EDA    │───>│ Preprocess   │───>│   Train   │───>│ Evaluate │───>│ Predict  │
│ data_loader  │    │  eda.py  │    │preprocessing │    │ train.py  │    │evaluate  │    │predict   │
└──────────────┘    └──────────┘    └──────────────┘    └───────────┘    └──────────┘    └──────────┘
      │                  │                 │                  │                │               │
  Validates         Saves plots      Encodes text,      Compares 4       Computes         Uses saved
  columns           to results/      scales numbers,    models, tunes    MAE, RMSE, R²,   model on
                                     splits 80/20       top 2, picks     generates plots   new data
                                                        the best
```

**Data flow**:
1. Raw CSV → `data_loader.py` validates it has the right columns
2. Raw DataFrame → `eda.py` generates visual analysis
3. Raw DataFrame → `preprocessing.py` transforms it into numbers the model can use
4. Processed numbers → `train.py` trains 4 models, tunes top 2, picks winner
5. Trained model + test data → `evaluate.py` measures performance
6. Saved model + new data → `predict.py` makes predictions

---

## Key ML Concepts Used

### OneHotEncoding (Why you see `Item_Potatoes`, `Area_India` in results)
The raw data has `Item = "Potatoes"` (text). ML models need numbers. OneHotEncoder creates a separate binary (0/1) column for each unique value:
```
Item = "Potatoes"  →  Item_Potatoes=1, Item_Rice=0, Item_Wheat=0, ...
Item = "Rice"      →  Item_Potatoes=0, Item_Rice=1, Item_Wheat=0, ...
```
This is why feature importance shows names like `Item_Potatoes` — they are the encoded versions of the original `Item` column.

### StandardScaler (Why we scale numbers)
Rainfall can be 0–3000 mm, but temperature is 0–35°C. Without scaling, models might think rainfall is "more important" just because it has bigger numbers. StandardScaler centers each feature to mean=0 and std=1, putting them on equal footing.

### Train-Test Split (Why we hold out 20%)
If we test the model on the same data it trained on, it will look perfect but fail on new data (overfitting). We hold out 20% of the data that the model NEVER sees during training, then test on it to get an honest performance estimate.

### Cross-Validation (Why 5 folds)
One train-test split might be "lucky" or "unlucky." Cross-validation repeats the process 5 times with different splits and averages the results, giving a more reliable estimate.

### Data Leakage (Why we split BEFORE preprocessing)
If we scale all data first and THEN split, the scaler has "seen" the test data's statistics. This is cheating — the model indirectly knows about test data. We always split FIRST, then fit the scaler on training data ONLY.

---

## Results

### Model Comparison (Phase 1 — Default Settings)

| Model | MAE (hg/ha) | Notes |
|-------|-------------|-------|
| Linear Regression | 29,413 | Very poor — the problem is non-linear |
| Ridge Regression | 29,364 | Same — regularization doesn't help a linear model here |
| Random Forest | 3,891 | Excellent — captures non-linear crop/country patterns |
| Gradient Boosting | 13,489 | Good but needs tuning |

### After Hyperparameter Tuning (Phase 2)

| Model | Before Tuning | After Tuning | Improvement |
|-------|--------------|-------------|-------------|
| Random Forest | 3,891 | 3,911 | ~same (already near-optimal) |
| Gradient Boosting | 13,489 | 7,055 | 48% better |

### Final Model — Random Forest

| Metric | Value | Meaning |
|--------|-------|---------|
| MAE | 3,500 hg/ha | Average prediction error ≈ 0.35 tonnes/ha |
| RMSE | 9,467 hg/ha | Some predictions have larger errors |
| R² | 0.9876 | Model explains 98.8% of yield variation |

### Top 5 Most Important Features

| Rank | Feature | Importance | Why It Makes Sense |
|------|---------|------------|-------------------|
| 1 | Item_Potatoes | 37.0% | Potatoes yield ~400,000 hg/ha vs wheat ~30,000 — crop type dominates |
| 2 | Item_Cassava | 10.3% | Another high-yield crop |
| 3 | Item_Sweet potatoes | 8.6% | Another high-yield crop |
| 4 | pesticides_tonnes | 7.0% | More pesticides = more intensive farming = higher yield |
| 5 | Area_India | 5.8% | India has unique yield patterns across all crops |

### Example Prediction
- **Input**: Rice in India, 2013, rainfall=1083mm, pesticides=36172t, temp=24°C
- **Predicted yield**: 35,808 hg/ha (≈ 3.58 tonnes/ha)
- **Real-world check**: India's actual rice yield was ~3.6 t/ha around 2013 — the model is accurate.

---

## Limitations and Future Work

### Limitations
- Dataset doesn't capture all factors: soil quality, irrigation availability, farming techniques, pest damage
- OneHotEncoding of Area (100+ countries) creates many features — could cause overfitting
- Pesticide data is at the national level, not per-crop or per-farm
- Model assumes relationships between features and yield are stable over time

### Future Enhancements (OPTIONAL)
- **Target encoding** for Area instead of OneHotEncoding (reduces feature count)
- **SHAP values** for deeper model interpretation (explains individual predictions)
- **Time-series features** (yield trend over past 5 years for each country-crop pair)
- **Web deployment** using Flask or Streamlit for a user-friendly interface
- **More data sources**: soil data, elevation, GDP per capita

---

## Tech Stack

| Library | Version | Purpose |
|---------|---------|---------|
| Python | 3.10+ | Programming language |
| pandas | ≥1.5.0 | Data loading and manipulation |
| numpy | ≥1.23.0 | Numerical operations |
| matplotlib | ≥3.6.0 | Plotting and visualization |
| seaborn | ≥0.12.0 | Statistical visualization (built on matplotlib) |
| scikit-learn | ≥1.2.0 | ML models, preprocessing, evaluation |
| joblib | ≥1.2.0 | Saving/loading model files |
