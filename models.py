import pandas as pd
import warnings
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
import numpy as np
import joblib
import os

# Suppress pandas warnings
warnings.filterwarnings('ignore', category=pd.errors.SettingWithCopyWarning)


def train_and_evaluate_models(df, features, target_col):
    """
    Trains and evaluates both a Random Forest and an XGBoost model with enhanced preprocessing.
    Also saves the trained models to disk.
    Uses temporal splitting by date to prevent data leakage.

    Args:
        df (pd.DataFrame): The merged and feature-engineered dataframe.
        features (list): A list of column names to be used as features.
        target_col (str): The name of the target column.
    
    Returns:
        A tuple containing y_test, y_pred_rf, y_pred_xgb, rf_model, xgb_model.
    """

    # Create feature matrix (X) and target vector (y)
    # 'df[features]' selects only the columns specified in the features list
    # This creates the input data for our machine learning model
    X = df[features]
    # 'df[target_col]' selects the target column that we want to predict
    y = df[target_col]

    # Handle any remaining NaN (missing) values by filling with median for numeric columns
    # This is important because machine learning models can't handle missing values
    for col in X.columns:
        # Check if the column contains numeric data
        if X[col].dtype in ['int64', 'float64']:
            # Fill numeric missing values with the median of that column
            X[col] = X[col].fillna(X[col].median())
        else:
            # For non-numeric columns, fill missing values with the most common value (mode)
            mode_val = X[col].mode()[0] if not X[col].mode().empty else 'Unknown'
            X[col] = X[col].fillna(mode_val)

    # Use temporal splitting by date to prevent data leakage
    # This is important for F1: we can use races that happened before the target race 
    # (even in the same year) to predict that race
    df_with_date = df.copy()
    
    # Ensure the date column exists and is properly formatted
    if 'date' not in df_with_date.columns:
        # If date column doesn't exist, create it from year and round (approximate)
        df_with_date['date'] = pd.to_datetime(df_with_date['year'].astype(str) + '-01-01', format='%Y-%m-%d')
    
    # Sort by date to ensure proper temporal order
    # This is crucial to prevent data leakage - we only want to use past data to predict future
    df_with_date = df_with_date.sort_values('date').reset_index(drop=True)
    
    # Use the last 20% of races chronologically for testing (most recent races)
    # This creates a realistic scenario: using past races to predict future races
    split_idx = int(0.8 * len(df_with_date))
    
    # Training data: races before the split date (80% of chronological data)
    # 'iloc[:split_idx]' selects all rows from the beginning up to (but not including) split_idx
    X_train = X.iloc[:split_idx]
    y_train = y.iloc[:split_idx]
    
    # Testing data: races from the split date onwards (last 20% of chronological data)
    # 'iloc[split_idx:]' selects all rows from split_idx to the end
    X_test = X.iloc[split_idx:]
    y_test = y.iloc[split_idx:]
    
    # Get year information for reporting purposes
    train_years = df.iloc[:split_idx]['year']
    test_years = df.iloc[split_idx:]['year']
    
    print('Training data: {} samples from years {}-{}'.format(X_train.shape[0], train_years.min(), train_years.max()))
    print('Testing data: {} samples from years {}-{}'.format(X_test.shape[0], test_years.min(), test_years.max()))
    print('Temporal split: Using all races up to a certain date for training, later races for testing')

    # --- Random Forest ---
    print('--- Training Random Forest for {} prediction ---'.format(target_col))
    # Create a Random Forest classifier with tuned hyperparameters
    # Random Forest creates multiple decision trees and combines their predictions
    rf_model = RandomForestClassifier(
        n_estimators=200,      # Number of trees in the forest (more trees = better performance but slower)
        max_depth=10,          # Maximum depth of each tree (limits complexity to prevent overfitting)
        min_samples_split=5,   # Minimum samples required to split an internal node (prevents overfitting)
        min_samples_leaf=2,    # Minimum samples required to be at a leaf node (prevents overfitting)
        random_state=42,       # Controls randomness for reproducible results
        n_jobs=-1             # Use all available processors for faster training
    )
    # Train the model using the training data
    # 'fit()' means "learn from the training examples"
    rf_model.fit(X_train, y_train)
    # Make predictions on the test set using the trained model
    # 'predict()' applies the learned patterns to new data
    y_pred_rf = rf_model.predict(X_test)

    # Evaluate the model's performance
    print('\nRandom Forest Accuracy for {}:'.format(target_col), accuracy_score(y_test, y_pred_rf))
    print('\nRandom Forest Classification Report for {}:\n'.format(target_col), classification_report(y_test, y_pred_rf))

    # --- XGBoost ---
    print('\n--- Training XGBoost for {} prediction ---'.format(target_col))
    # Create an XGBoost classifier with tuned hyperparameters
    # XGBoost is a gradient boosting algorithm that builds trees sequentially to correct errors
    xgb_model = XGBClassifier(
        n_estimators=300,        # Number of boosting rounds (trees to build)
        max_depth=6,             # Maximum depth of each tree (controls complexity)
        learning_rate=0.1,       # Step size shrinkage to prevent overfitting (how much to shrink each tree's contribution)
        subsample=0.8,           # Subsample ratio of the training instances (0.8 = use 80% of data for each tree)
        colsample_bytree=0.8,    # Subsample ratio of columns when constructing each tree (0.8 = use 80% of features for each tree)
        random_state=42,         # Controls randomness for reproducible results
        n_jobs=-1                # Use all available processors for faster training
    )
    # Train the XGBoost model using the training data
    xgb_model.fit(X_train, y_train)
    # Make predictions on the test set using the trained XGBoost model
    y_pred_xgb = xgb_model.predict(X_test)

    # Evaluate the XGBoost model's performance
    print('\nXGBoost Accuracy for {}:'.format(target_col), accuracy_score(y_test, y_pred_xgb))
    print('\nXGBoost Classification Report for {}:\n'.format(target_col), classification_report(y_test, y_pred_xgb))

    # Create models directory if it doesn't exist
    # 'os.makedirs()' creates directories, 'exist_ok=True' prevents error if directory already exists
    os.makedirs('models', exist_ok=True)
    
    # Save the trained models with target-specific names using joblib
    # 'joblib.dump()' saves the trained model to a file so we can use it later without retraining
    joblib.dump(rf_model, 'models/random_forest_model_{}.pkl'.format(target_col))
    joblib.dump(xgb_model, 'models/xgboost_model_{}.pkl'.format(target_col))
    print('\nModels for {} saved to \'models/\' directory'.format(target_col))
    
    # Also save the feature list for future use (only once)
    if not os.path.exists('models/features.pkl'):
        # Save the list of features so we know what columns to use when making future predictions
        joblib.dump(features, 'models/features.pkl')
        print("Feature list saved to 'models/features.pkl'")

    return y_test, y_pred_rf, y_pred_xgb, rf_model, xgb_model


def train_and_evaluate_both_targets(df, features):\n    \"\"\"\n    Trains models for both podium and winner prediction tasks using temporal splits by race date.\n    \n    Args:\n        df (pd.DataFrame): The merged and feature-engineered dataframe.\n        features (list): A list of column names to be used as features.\n    \n    Returns:\n        Dictionary with results for each target.\n    \"\"\"\n    # Create an empty dictionary to store results for both targets\n    results = {}\n    \n    # Inform about temporal splitting\n    print('=== TEMPORAL CROSS-VALIDATION: Using races UP TO date X for training, AFTER date X for testing ===')\n    print('Dataset covers races from {} to {}'.format(df['year'].min(), df['year'].max()))\n    print('Total races in dataset: {}\\n'.format(len(df)))\n    print('This simulates realistic F1 prediction: using all prior race data (including same year) to predict upcoming races')\n    \n    # Train for podium prediction (predicting if a driver will finish in top 3)\n    print('=== TRAINING FOR PODIUM PREDICTION ===')\n    # Call the train_and_evaluate_models function with target column 'podium'\n    # This returns test labels, predictions from both models, and the trained models themselves\n    y_test_podium, y_pred_rf_podium, y_pred_xgb_podium, rf_podium, xgb_podium = train_and_evaluate_models(\n        df, features, 'podium'\n    )\n    # Store all results for the podium prediction in the results dictionary\n    results['podium'] = {\n        'y_test': y_test_podium,      # True labels for podium from the test set\n        'y_pred_rf': y_pred_rf_podium,  # Random Forest predictions for podium\n        'y_pred_xgb': y_pred_xgb_podium,  # XGBoost predictions for podium\n        'rf_model': rf_podium,        # Trained Random Forest model for podium\n        'xgb_model': xgb_podium       # Trained XGBoost model for podium\n    }\n    \n    # Train for winner prediction (predicting if a driver will finish in 1st place)\n    print('\\n\\n=== TRAINING FOR WINNER PREDICTION ===')\n    # Call the train_and_evaluate_models function with target column 'winner'\n    y_test_winner, y_pred_rf_winner, y_pred_xgb_winner, rf_winner, xgb_winner = train_and_evaluate_models(\n        df, features, 'winner'\n    )\n    # Store all results for the winner prediction in the results dictionary\n    results['winner'] = {\n        'y_test': y_test_winner,      # True labels for winner from the test set\n        'y_pred_rf': y_pred_rf_winner,  # Random Forest predictions for winner\n        'y_pred_xgb': y_pred_xgb_winner,  # XGBoost predictions for winner\n        'rf_model': rf_winner,        # Trained Random Forest model for winner\n        'xgb_model': xgb_winner       # Trained XGBoost model for winner\n    }\n    \n    return results


def predict_last_race(df, features, target_col):
    """
    Trains models on all data except the last race, then tests on just the last race.
    This simulates real-world F1 prediction: using all available data to predict the next upcoming race.
    
    Args:
        df (pd.DataFrame): The merged and feature-engineered dataframe.
        features (list): A list of column names to be used as features.
        target_col (str): The name of the target column.
    
    Returns:
        Predictions for the last race (podium and winner).
    """
    # Sort by year and round to ensure proper temporal order
    # This ensures we can correctly identify the last race chronologically
    df_sorted = df.sort_values(['year', 'round']).reset_index(drop=True)
    
    # Find the last race by getting the max year/round values
    # First find the maximum year in the dataset
    max_year = df_sorted['year'].max()
    # Then find the maximum round number in that year (this is the last race)
    max_round = df_sorted[df_sorted['year'] == max_year]['round'].max()
    
    # Create boolean masks to separate the last race from all other races
    # 'last_race_mask' will be True for all rows that belong to the last race
    last_race_mask = (df_sorted['year'] == max_year) & (df_sorted['round'] == max_round)
    # '~' is the NOT operator, so 'training_mask' will be True for all races EXCEPT the last one
    training_mask = ~last_race_mask
    
    # Prepare training and testing data
    # Training data: all races except the last race
    # 'df_sorted[training_mask][features]' selects rows that are NOT in the last race, then only the feature columns
    X_train = df_sorted[training_mask][features]
    y_train = df_sorted[training_mask][target_col]  # True labels for all races except the last one
    
    # Testing data: only the last race
    # 'df_sorted[last_race_mask][features]' selects rows that ARE in the last race, then only the feature columns
    X_test = df_sorted[last_race_mask][features]
    y_test = df_sorted[last_race_mask][target_col]  # True labels for the last race
    
    print('=== PREDICTING THE LAST RACE ===')
    print('Training on races from {}-{}'.format(df_sorted[training_mask]['year'].min(), df_sorted[training_mask]['year'].max()))
    print('Predicting the last race: Year {}, Round {}'.format(max_year, max_round))
    print('Training samples: {}, Test samples: {}'.format(len(X_train), len(X_test)))
    
    # Handle any remaining NaN (missing) values by filling with median for numeric columns
    # This is applied to both training and test sets to ensure consistency
    for col in X_train.columns:
        if X_train[col].dtype in ['int64', 'float64']:
            median_val = X_train[col].median()
            X_train[col] = X_train[col].fillna(median_val)  # Fill training set
            X_test[col] = X_test[col].fillna(median_val)    # Fill test set with same value
        else:
            mode_val = X_train[col].mode()[0] if not X_train[col].mode().empty else 'Unknown'
            X_train[col] = X_train[col].fillna(mode_val)   # Fill training set
            X_test[col] = X_test[col].fillna(mode_val)     # Fill test set with same value
    
    # --- Random Forest ---
    print('--- Training Random Forest for {} prediction ---'.format(target_col))
    # Create and train a Random Forest model
    rf_model = RandomForestClassifier(
        n_estimators=200,      # Number of trees in the forest
        max_depth=10,          # Maximum depth of each tree
        min_samples_split=5,   # Minimum samples required to split an internal node
        min_samples_leaf=2,    # Minimum samples required to be at a leaf node
        random_state=42,       # Controls randomness for reproducible results
        n_jobs=-1              # Use all available processors for faster training
    )
    # Train the model using all races except the last one
    rf_model.fit(X_train, y_train)
    
    # --- XGBoost ---
    print('--- Training XGBoost for {} prediction ---'.format(target_col))
    # Create and train an XGBoost model
    xgb_model = XGBClassifier(
        n_estimators=300,        # Number of boosting rounds (trees to build) 
        max_depth=6,             # Maximum depth of each tree
        learning_rate=0.1,       # Step size shrinkage to prevent overfitting
        subsample=0.8,           # Subsample ratio of the training instances
        colsample_bytree=0.8,    # Subsample ratio of columns when constructing each tree
        random_state=42,         # Controls randomness for reproducible results
        n_jobs=-1                # Use all available processors for faster training
    )
    # Train the model using all races except the last one
    xgb_model.fit(X_train, y_train)
    
    # Make predictions on the test set (the last race)
    # These will be binary predictions (0 or 1) for each driver in the last race
    rf_pred = rf_model.predict(X_test)   # Random Forest predictions
    xgb_pred = xgb_model.predict(X_test) # XGBoost predictions
    
    # Also get prediction probabilities for more nuanced results
    # These will show how confident the model is in each prediction (0.0 to 1.0)
    rf_proba = rf_model.predict_proba(X_test)  # Probability for each class (0 and 1)
    xgb_proba = xgb_model.predict_proba(X_test)  # Probability for each class (0 and 1)
    
    # Prepare results dataframe
    # Start with basic race information for the drivers in the last race
    results_df = df_sorted[last_race_mask][['year', 'round', 'driver', 'circuitId']].copy()
    # Add the binary predictions from both models
    results_df['Predicted_RF'] = rf_pred   # Random Forest prediction (0 or 1)
    results_df['Predicted_XGB'] = xgb_pred # XGBoost prediction (0 or 1)
    # Add the probabilities for the positive class (1 = podium/winner)
    # '[:, 1]' selects the second column (index 1) of the probability matrix, which is P(class=1)
    results_df['RF_Proba_1'] = rf_proba[:, 1]  # Probability that Random Forest assigns to positive class
    results_df['XGB_Proba_1'] = xgb_proba[:, 1]  # Probability that XGBoost assigns to positive class
    
    print('Last race {} predictions:'.format(target_col))
    print(results_df[['driver', 'Predicted_RF', 'Predicted_XGB', 'RF_Proba_1', 'XGB_Proba_1']].to_string())
    
    # Save the model trained on all races except the last one
    # This allows us to use the model later without retraining
    os.makedirs('models', exist_ok=True)
    if target_col == 'podium':
        # Save models with names that indicate they're for podium prediction of the last race
        joblib.dump(rf_model, 'models/random_forest_model_last_race_podium.pkl')
        joblib.dump(xgb_model, 'models/xgboost_model_last_race_podium.pkl')
    else:
        # Save models with names that indicate they're for winner prediction of the last race
        joblib.dump(rf_model, 'models/random_forest_model_last_race_winner.pkl')
        joblib.dump(xgb_model, 'models/xgboost_model_last_race_winner.pkl')
    print('Models for last race prediction saved')
    
    return {
        'rf_predictions': rf_pred,        # Binary predictions from Random Forest
        'xgb_predictions': xgb_pred,      # Binary predictions from XGBoost
        'rf_probabilities': rf_proba,     # Full probability matrix from Random Forest
        'xgb_probabilities': xgb_proba,   # Full probability matrix from XGBoost
        'results_df': results_df,         # DataFrame with all prediction results
        'rf_model': rf_model,             # Trained Random Forest model
        'xgb_model': xgb_model            # Trained XGBoost model
    }