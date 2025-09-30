# Formula 1 Podium Prediction Model

## Overview
This project predicts whether a Formula 1 driver will finish on the podium (top 3) using machine learning models trained on historical F1 data from 1950-2024. The project is designed to help beginners understand machine learning concepts with real-world applications.

## What You'll Learn
This project demonstrates several important machine learning concepts that are valuable for beginners:
- **Pandas DataFrames**: How to manipulate and analyze data with pandas (like Excel but with code)
- **Feature Engineering**: Creating new data features to help machine learning models make better predictions
- **Temporal Cross-Validation**: A technique to avoid data leakage by using past data to predict future events
- **Machine Learning Models**: Training and evaluating Random Forest and XGBoost classifiers
- **Data Visualization**: Creating charts and graphs to understand model performance

## Features
- **Enhanced Feature Engineering**: Over 20 advanced features including:
  - Driver career statistics (wins, podiums, win rates) - showing how past performance predicts future results
  - Constructor performance metrics - team performance affects driver results
  - Track-specific performance measures - some drivers excel at certain circuits
  - Historical form and momentum indicators - recent performance trends
  - Time-based features and seasonal progress - how far through the season we are
  - Grid position categories - where drivers start affects where they finish
  - Lag features (previous race performance) - how performance in the last race affects current race
  - Consistency metrics - how reliably a driver performs

## Prediction Targets
- **Podium Prediction**: Predicts if a driver will finish in top 3 positions (more challenging than predicting just a win)
- **Winner Prediction**: Predicts if a driver will win the race (position 1) - generally easier since there's only one winner

## Models
- **Random Forest**: Configured with 200 estimators for robust ensemble learning (think of it as consulting many experts and taking their collective opinion)
- **XGBoost**: Tuned with 300 estimators and optimized hyperparameters for high performance (a powerful gradient boosting algorithm)

## Performance (After Data Leakage Correction with Realistic Temporal Splits)
Model accuracy on test data (the most recent races):
- **XGBoost Podium Prediction**: ~88.17% accuracy (on 2016-2024 test set) - predicting if a driver will finish top 3
- **XGBoost Winner Prediction**: ~95.19% accuracy (on 2016-2024 test set) - predicting if a driver will win
- **Random Forest Podium Prediction**: ~90.64% accuracy (on 2016-2024 test set)
- **Random Forest Winner Prediction**: ~95.26% accuracy (on 2016-2024 test set)

## Architecture
- `main.py`: Main execution script - this is where the program starts and coordinates everything
- `models.py`: ML model definition and training functions - contains the actual machine learning code
- `feature_engineering.py`: Advanced feature creation and preprocessing - creates the input data for models
- `interactive_analysis.py`: Creates interactive visualizations to explore the data
- `README.md`: This file

## Data Sources
Uses the Formula 1 World Championship dataset (1950-2020) from Kaggle, with potential for expansion to 2024 data. The data includes:
- Race results (positions, points, times)
- Driver information (names, nationalities, birthdates)
- Constructor information (team names, nationalities)
- Race information (circuit names, dates, seasons)

## Recent Failed Predictions
The model outputs the 10 most recent incorrect predictions for both podium and winner prediction tasks, particularly focusing on recent years (2023-2024) to analyze where the model struggles. This helps identify areas for improvement.

## Model Persistence
Trained models are saved in the `models/` directory for future use and deployment, with separate models for podium and winner prediction. This means you only need to train once and can use the model many times.

## Data Leakage Prevention
Preventing data leakage is crucial for realistic predictions (using only information that would have been available at the time of prediction):
- **Temporal Cross-Validation by Race Date**: Using races UP TO a certain date for training, races AFTER that date for testing
- **Realistic F1 Predictions**: Using all prior race data (including same year) to predict upcoming races
- **Historical-Only Features**: All features computed using only information available prior to each race
- **Removed Leaked Features**: Features that used outcome data (like grid_position_diff) were removed

## Recent Prediction Failures (2023-2024)
The model outputs the 10 most recent incorrect predictions. In the most recent data:
- 2024 Abu Dhabi Grand Prix: Charles Leclerc - Predicted not to podium (0), but actually podiumed (1)

This indicates areas where the model may need additional feature engineering or retraining.

## Understanding Pandas Operations
If you're new to pandas (the data manipulation library used in this project), here are key concepts:
- **DataFrame**: A table of data with rows and columns (like a spreadsheet)
- **merge()**: Combines two DataFrames based on matching columns (like a database JOIN or Excel VLOOKUP)
- **iloc[]**: Selects rows by position (integer location)
- **loc[]**: Selects rows and columns by label/name
- **groupby()**: Groups data by one or more columns for aggregations
- **apply()**: Applies a function to each element or row/column
- **concat()**: Stacks DataFrames vertically or horizontally

## Requirements
- pandas: For data manipulation and analysis
- scikit-learn: For machine learning algorithms and utilities
- xgboost: For gradient boosting algorithms
- matplotlib: For creating static visualizations
- numpy: For numerical operations
- plotly: For creating interactive visualizations

## Getting Started
1. Install the required packages: `pip install pandas scikit-learn xgboost matplotlib numpy plotly`
2. Download the F1 dataset from Kaggle
3. Run `main.py` to train and evaluate the models
4. Explore the results and generated charts