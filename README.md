# Auto ML Trainer

This project provides a simple automated machine learning trainer for CSV datasets. It can train either a linear regression model for regression tasks or a classification ensemble for classification tasks.

## What it does

The script in trainer.py will:

- load a CSV dataset
- split the data into training and test sets
- generate an exploratory data analysis (EDA) report
- train a model based on the task type you choose
- save the trained model to disk
- generate PDF reports with model performance metrics

## Supported tasks

- linear: trains a LinearRegression model
- classification: trains an ensemble model using Random Forest and Gradient Boosting with Optuna-based hyperparameter tuning

## Requirements

Install the required Python packages:

```bash
pip install pandas matplotlib seaborn optuna ydata-profiling scikit-learn joblib
```

## Usage

1. Place your dataset CSV file in the project folder or provide its full path.
2. Run the script:

```bash
python trainer.py
```

3. When prompted, enter:
   - the full name/path of the CSV file
   - the target column name
   - either linear or classification (lowercase)

## Example

```text
dataset full name and file should be in csv format: data.csv
write the target column: price
linear or classification(type in lowercase): linear
```

## Output files

The script generates the following files:

- eda_report.html: HTML report from the EDA step
- linear_regression_result.pdf: PDF report for linear regression results
- model_result.pdf: PDF report for the classification model results
- linear_model.joblib: saved linear regression model
- classification_model.joblib: saved classification ensemble model

## Notes

- The input dataset must be a CSV file.
- The target column should exist in the dataset.
- Categorical features are converted using one-hot encoding.
- For classification tasks, the target column is label-encoded automatically if it contains text values.
- you can copy the code and run it in your .ipynb file too if you face any problem with downloading the resources
