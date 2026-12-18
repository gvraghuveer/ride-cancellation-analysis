# Ride Cancellation Analysis

A machine-learning notebook for exploring ride-booking data and comparing two classifiers that predict whether a ride booking will be successful or cancelled.

## Project Overview

The analysis covers:

- Loading and inspecting the Ola/Uber-style ride booking dataset
- Cleaning missing values and dropping unused columns
- Mapping booking statuses to binary labels (`0` for success, `1` for cancelled)
- Creating time-of-day categories from booking times
- Exploring correlations and booking patterns through visualizations
- Training Random Forest and Logistic Regression classifiers
- Evaluating models with accuracy, classification reports, and confusion matrices

## Dataset

The project uses [`data/Bookings.csv`](data/Bookings.csv), containing 103,024 rows and 20 columns.

Example fields include:

- `Date` and `Time`
- `Booking_ID` and `Booking_Status`
- `Vehicle_Type`
- `Pickup_Location` and `Drop_Location`
- `Payment_Method`
- `Ride_Distance`
- `Booking_Value`
- `Driver_Ratings` and `Customer_Rating`
- Cancellation and incomplete ride details

The notebook was designed around the [Ola and Uber Ride Booking and Cancellation Data](https://www.kaggle.com/datasets/hetmengar/ola-and-uber-ride-booking-and-cancellation-data) dataset.

## Notebook

The complete workflow is in [`R25EF084_Code.ipynb`](R25EF084_Code.ipynb).

It includes:

1. Importing pandas, Matplotlib, Seaborn, and scikit-learn.
2. Loading the CSV with pandas.
3. Reviewing data types, missing values, and summary statistics.
4. Filling missing ratings with mean values and missing payment methods with the mode.
5. Converting `Booking_Status` into binary classes.
6. Generating four time categories: Morning, Afternoon, Evening, and Night.
7. Plotting a correlation heatmap and booking-status count plots.
8. Encoding categorical features with one-hot/dummy variables.
9. Training and evaluating Random Forest and Logistic Regression models.

## Model Results

The notebook's recorded evaluation run produced:

| Model | Accuracy |
|---|---:|
| Random Forest Classifier | 58% |
| Logistic Regression | 62% |

The Logistic Regression result is biased toward predicting successful bookings and does not identify cancelled bookings in this run. A production-oriented analysis should preserve the real target-label relationship, use stratified validation or cross-validation, address class imbalance, and compare additional metrics such as recall and F1-score.

> Note: The notebook currently shuffles the target variable independently of the feature data. This is useful as a demonstration of feature independence, but it does not represent a realistic predictive training setup and should not be used as a performance claim without further validation.

## Requirements

The notebook uses:

- Python 3
- pandas
- Matplotlib
- Seaborn
- scikit-learn
- Jupyter Notebook or JupyterLab

Install the required packages with:

```bash
pip install pandas matplotlib seaborn scikit-learn jupyter
```

## Getting Started

1. Clone or download this repository.
2. Install the dependencies above.
3. Launch Jupyter:

```bash
jupyter notebook
```

4. Open `R25EF084_Code.ipynb`.
5. Run the notebook cells from top to bottom.

Ensure the working directory is the project root because the notebook loads the dataset using:

```python
df = pd.read_csv("data/Bookings.csv")
```

## Project Structure

```text
ride-cancellation-analysis/
├── R25EF084_Code.ipynb
├── README.md
└── data/
    └── Bookings.csv
```

## Possible Improvements

- Preserve the original relationship between features and booking outcomes.
- Use a stratified train-test split and cross-validation.
- Tune hyperparameters and handle class imbalance.
- Compare additional models and feature-selection approaches.
- Evaluate precision, recall, F1-score, ROC-AUC, and confusion matrices.
- Add exported plots and a summary of findings.
