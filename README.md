# Industrial Machine Intelligence System

An AI-powered predictive maintenance project that uses machine learning to predict potential industrial machine failures based on sensor measurements.

## Project Overview

This project analyzes industrial machine sensor data and predicts whether a machine is likely to experience a failure.

It uses machine learning algorithms and a Streamlit dashboard to provide interactive predictions and feature importance analysis.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Streamlit

## Machine Learning Models

- Logistic Regression
- Random Forest Classifier

Random Forest was selected based on validation Average Precision.

## Key Features

- Industrial dataset analysis
- Exploratory Data Analysis (EDA)
- Machine failure prediction
- Model comparison
- Prediction threshold tuning
- Feature importance using permutation importance
- Interactive Streamlit dashboard
- Prediction history during the current session

## Dataset

AI4I 2020 Predictive Maintenance Dataset from the UCI Machine Learning Repository.

The dataset contains 10,000 records and 14 columns. It is a synthetic dataset designed to simulate industrial predictive maintenance scenarios.

## Model Performance

Selected Random Forest model, evaluated on the held-out test set:

| Metric | Result |
|---|---:|
| Accuracy | 96.10% |
| Precision | 46.03% |
| Recall | 85.29% |
| F1-Score | 59.79% |
| ROC-AUC | 96.79% |
| Average Precision | 72.69% |

The prediction threshold was selected using validation data to target 80% recall.

## How to Run

1. Clone the repository.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the Streamlit application:

```bash
streamlit run app.py
```

## Project Structure

```text
Industrial-Machine-Intelligence-System/
├── app.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── notebooks/
├── reports/
├── src/
│   ├── check_data.py
│   ├── eda.py
│   ├── train_model.py
│   └── feature_importance.py
└── requirements.txt
```

## Disclaimer

This is an educational machine learning project using synthetic data. It is not validated for real industrial deployment or safety-critical decisions.

## Author

**Aditya Krushnadev Chavan**

B.E. Artificial Intelligence and Data Science Student