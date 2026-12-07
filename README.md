# IDXExchange Data Science Internship – Fall 2026 Cohort

## Overview

The goal of this project is to develop an end-to-end data science pipeline using Multiple Listing Service (MLS) housing data. The project focuses on exploring, cleaning, preprocessing, and modeling residential real estate data to predict housing sale prices.

The pipeline includes data collection, exploratory data analysis, feature engineering, model development, hyperparameter tuning, and model evaluation. A Streamlit application is also developed to allow users to enter property characteristics and receive an estimated sale price.

## Dataset Source

The dataset consists of California residential real estate transaction data collected through the California Regional Multiple Listing Service (CRMLS).

- **Source:** MLS data provided through IDXExchange.
- **Collection:** Data is collected and organized by month.
- **Target Variable:** `ClosePrice`
- **Property Types:** Residential properties, specifically single-family residences.

The dataset contains property characteristics, listing information, geographic information, and final transaction prices.

## Preprocessing

Data exploration and preprocessing are primarily performed in `01_exploration.ipynb` and `02_preprocessing.ipynb`.

The preprocessing pipeline focuses on improving data quality and preparing the dataset for machine learning.

Key preprocessing steps include:

1. **Data Cleaning**
   - Remove duplicate housing listings.
   - Identify columns with high percentages of missing values.
   - Remove features that provide insufficient usable information.
   - Handle missing values in the remaining features.

2. **Data Filtering**
   - Restrict the dataset to residential properties.
   - Further filter for single-family residences.
   - Remove records with missing closing prices or closing dates.
   - Remove records with non-positive closing prices.

3. **Feature Engineering**
   - Convert `CloseDate` into a datetime format.
   - Convert `ClosePrice` and other numerical features into appropriate numeric types.
   - Separate numerical and categorical features.
   - Encode categorical variables using appropriate encoding techniques.

4. **Train/Test Splitting**
   - Use a chronological split based on closing dates.
   - Train on historical transactions and evaluate on more recent transactions.
   - Prevent future transaction data from being used to predict past transactions.

5. **Memory Optimization**
   - Use sparse matrices to store processed feature data.
   - Save processed training and testing datasets as `.npz` files to reduce memory consumption.

## Models Tested

Several regression models were implemented and compared to determine which performed best at predicting residential property sale prices.

| Model | Description |
|---|---|
| Dummy Regressor | Establishes a baseline using the average training sale price. |
| Linear Regression | Establishes a baseline machine learning regression model. |
| Decision Tree Regressor | Captures nonlinear relationships between property features and sale prices. |
| Tuned Decision Tree | Uses hyperparameter tuning to optimize decision tree performance. |
| Random Forest Regressor | Combines multiple decision trees to improve predictive performance. |
| XGBoost Regressor | Uses gradient boosting to improve prediction accuracy. |
| Tuned XGBoost | Uses GridSearchCV and TimeSeriesSplit to identify better hyperparameters. |

## Best Results

Models were evaluated using the following metrics:

- **R²:** Measures how much variation in sale prices is explained by the model.
- **MAE:** Measures the average absolute difference between predicted and actual sale prices.
- **RMSE:** Measures prediction error while penalizing larger errors more heavily.

### Week 5 Model Comparison

The following results represent the reported Week 5 model comparison:

| Model | Test R² | Test MAE | Test RMSE |
|---|---:|---:|---:|
| Linear Regression | 0.9644 | $63,662.49 | $207,614.56 |
| Decision Tree | 0.9615 | $61,289.94 | $216,124.85 |
| Random Forest | **0.9672** | **$51,464.56** | **$199,478.88** |

### Best Performing Model

The Random Forest Regressor achieved the strongest overall results in this comparison:

- **Test R²:** 0.9672
- **Test MAE:** $51,464.56
- **Test RMSE:** $199,478.88

This model outperformed Linear Regression and Decision Tree Regression across all three reported evaluation metrics.

XGBoost and additional tuned models were also explored in the advanced modeling stage.

## Project Structure

The project is organized into the following notebooks and application files:

| File | Description |
|---|---|
| `crmls_sold.py` | MLS data collection and retrieval. |
| `01_exploration.ipynb` | Initial data exploration and analysis. |
| `02_preprocessing.ipynb` | Data cleaning, filtering, and feature preprocessing. |
| `03_baseline_model.ipynb` | Baseline regression models and initial evaluation. |
| `04_model_comparison.ipynb` | Comparison of multiple machine learning models. |
| `05_advanced_models.ipynb` | Advanced modeling, XGBoost, and hyperparameter tuning. |
| `06_evaluation.ipynb` | Model evaluation, prediction analysis, and visualizations. |
| `app.py` | Streamlit application for interactive house price predictions. |
| `house_price_model.joblib` | Serialized model used by the Streamlit application. |

## How to Re-Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/reeantran/IDX-Exchange-Data-Science.git

cd IDX-Exchange-Data-Science
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**macOS/Linux:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip

pip install pandas numpy matplotlib seaborn scipy scikit-learn xgboost joblib jupyter streamlit
```

### 4. Run the Jupyter Notebooks

Start Jupyter Notebook:

```bash
jupyter notebook
```

Run the notebooks in the following order:

1. `01_exploration.ipynb`
2. `02_preprocessing.ipynb`
3. `03_baseline_model.ipynb`
4. `04_model_comparison.ipynb`
5. `05_advanced_models.ipynb`
6. `06_evaluation.ipynb`

**Important:** Run the notebooks sequentially because later notebooks depend on datasets and preprocessing artifacts generated by earlier notebooks.

The processed datasets and model artifacts must be generated before running the corresponding modeling and evaluation notebooks.

## To run the Streamlit Application

The project includes an interactive Streamlit application that predicts residential property sale prices based on user-provided property characteristics.

### 1. Generate the Saved Model

Run the model-saving section in `05_advanced_models.ipynb` to train and export the application model.

The serialized model should be saved as:

```text
house_price_model.joblib
```

Place this file in the same directory as `app.py`.

### 2. Install Streamlit Dependencies

```bash
pip install streamlit pandas joblib xgboost scikit-learn
```

### 3. Launch the Application

From the project directory, run:

```bash
python -m streamlit run app.py
```

The application should open in your browser at:

```text
http://localhost:8501
```

### 4. Using the Application

Users can enter the following property characteristics:

- Living Area
- Number of Bedrooms
- Number of Bathrooms
- Lot Size

After entering the property information, the application generates an estimated residential sale price using the saved machine learning model.

## Technologies Used

- **Python:** Primary programming language.
- **Pandas & NumPy:** Data manipulation and numerical computation.
- **Matplotlib & Seaborn:** Data visualization.
- **Scikit-learn:** Data preprocessing, regression models, and evaluation.
- **XGBoost:** Gradient boosting regression.
- **SciPy:** Sparse matrix storage and processing.
- **Jupyter Notebook:** Exploratory analysis and model development.
- **Streamlit:** Interactive machine learning application.
- **Joblib:** Model serialization and loading.

## Conclusion

This project demonstrates an end-to-end machine learning workflow for residential real estate price prediction using MLS transaction data.

Multiple regression algorithms were implemented and evaluated, with Random Forest achieving the strongest reported performance in the Week 5 comparison. Advanced modeling techniques, including XGBoost and hyperparameter tuning, were also explored.

The final application provides an accessible interface for generating housing price predictions from basic property characteristics.
