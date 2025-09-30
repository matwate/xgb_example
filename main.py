import pandas as pd
import matplotlib.pyplot as plt
from models import train_and_evaluate_models, train_and_evaluate_both_targets, predict_last_race
from feature_engineering import engineer_advanced_features, select_features_for_model, encode_categorical_features
from sklearn.metrics import accuracy_score

# --- 1. DATA LOADING ---
# Define the path to the dataset.
data_path = "/home/matwa/.cache/kagglehub/datasets/rohanrao/formula-1-world-championship-1950-2020/versions/24"

# Load the core tables into pandas DataFrames.
# Pandas DataFrames are like Excel spreadsheets stored in memory, with rows and columns
# Each CSV file becomes a DataFrame with columns matching the CSV file's columns
races = pd.read_csv(data_path + "/races.csv")       # Contains race information (year, round, circuit, etc.)
results = pd.read_csv(data_path + "/results.csv")   # Contains race results (position, points, driver, constructor)
drivers = pd.read_csv(data_path + "/drivers.csv")   # Contains driver information (name, nationality, etc.)
constructors = pd.read_csv(data_path + "/constructors.csv")  # Contains constructor information (team names, nationality)

# --- 2. DATA MERGING ---
# Merge the tables to create a single, comprehensive dataset.
# The .merge() function is like doing a VLOOKUP in Excel - it joins DataFrames based on matching columns
# 'on' specifies which column to match on
# 'suffixes' adds prefixes to column names that exist in both DataFrames to avoid confusion
df = results.merge(races, on="raceId", suffixes=('_result', '_race'))      # Join results with race details
df = df.merge(drivers, on="driverId", suffixes=('_result', '_driver'))     # Join with driver details
df = df.merge(constructors, on="constructorId", suffixes=('_driver', '_constructor'))  # Join with constructor details

# --- 3. FEATURE ENGINEERING ---
# Create new features to help the model make better predictions.
# Convert 'position' column to numeric values, setting non-numeric values to NaN
df['position'] = pd.to_numeric(df['position'], errors='coerce')
# Remove rows where 'position' is NaN (missing values)
df.dropna(subset=['position'], inplace=True)  # 'inplace=True' modifies the original DataFrame

# Apply advanced feature engineering
# This function creates many new columns with driver/constructor statistics and performance metrics
df = engineer_advanced_features(df)

# Select features for the model
# Get the list of columns that will be used as input features for the machine learning model
features = select_features_for_model()

# Encode categorical features
# Convert text categories (like 'Front_row', 'Top_third') into numerical values that ML models can understand
df, features = encode_categorical_features(df, features)

# --- 4. MODEL TRAINING & EVALUATION ---
# Train and evaluate the models for both podium and winner prediction
# This function trains both Random Forest and XGBoost models on the data
# It splits the data by date (temporal split) to prevent data leakage
results = train_and_evaluate_both_targets(df, features)

# --- 5. RESULTS COMPARISON & ERROR ANALYSIS ---
# Analyze results for both podium and winner predictions

for target_name, target_results in results.items():
    print("\n=== {} PREDICTION ANALYSIS ===".format(target_name.upper()))
    
    y_test = target_results['y_test']  # True labels from the test set
    y_pred_xgb = target_results['y_pred_xgb']  # Predicted labels from XGBoost model
    
    # Use the XGBoost predictions for further analysis, as it performed slightly better.
    # Create a new DataFrame with just the test data, using .loc to select rows by their index
    comparison_df = df.loc[y_test.index].copy()  # Copy the rows that were in the test set
    comparison_df['Predicted'] = y_pred_xgb      # Add the predicted values
    comparison_df['Actual'] = y_test             # Add the actual true values

    # Rename the driver name column for clarity
    comparison_df.rename(columns={'name_driver': 'circuit'}, inplace=True)
    # Select only specific columns to make the output more readable
    comparison_df = comparison_df[['year', 'circuit', 'driver', 'Actual', 'Predicted']]

    print("\n{} Prediction - Comparison of Actual vs. Predicted (first 10 rows):\n".format(target_name.title()), comparison_df.head(10))

    # Get incorrect predictions by comparing actual vs predicted values
    # This creates a boolean mask where True means the prediction was wrong
    incorrect_predictions = comparison_df[comparison_df['Actual'] != comparison_df['Predicted']]
    print("\n{} Prediction - Incorrect Predictions (first 10 rows):\n".format(target_name.title()), incorrect_predictions.head(10))

    # Get the 10 most recent failed predictions for 2023 and 2024
    recent_incorrect_predictions = incorrect_predictions[
        (incorrect_predictions['year'] >= 2023) & (incorrect_predictions['year'] <= 2024)
    ].sort_values(by='year', ascending=False).head(10)  # Sort by year (newest first) and take top 10

    print("\n{} Prediction - Recent Incorrect Predictions (2023-2024):\n".format(target_name.title()), recent_incorrect_predictions)

    # Show any other recent predictions if there are fewer than 10 from 2023-2024
    if len(recent_incorrect_predictions) < 10:
        additional_predictions = incorrect_predictions[
            (incorrect_predictions['year'] < 2023)
        ].sort_values(by='year', ascending=False).head(10 - len(recent_incorrect_predictions))
        
        if not additional_predictions.empty:
            print("\n{} Prediction - Additional Recent Failed Predictions (total of 10, including {} from 2023-2024):\n".format(
                  target_name.title(), len(recent_incorrect_predictions)), 
                  pd.concat([recent_incorrect_predictions, additional_predictions]))

    # --- Error Analysis by Era ---
    # Create an 'era' column by grouping years in decades (e.g., 1950s, 1960s, etc.)
    # The // operator performs integer division, so 1957 // 10 = 195, then multiply by 10 = 1950
    comparison_df['era'] = (comparison_df['year'] // 10) * 10
    
    # Count how many incorrect predictions occurred in each era
    incorrect_predictions = comparison_df[comparison_df['Actual'] != comparison_df['Predicted']]
    incorrect_by_era = incorrect_predictions['era'].value_counts().sort_index()  # Count occurrences and sort by era
    
    # Count total predictions in each era
    total_by_era = comparison_df['era'].value_counts().sort_index()  # Count total and sort by era
    
    # Calculate percentage of incorrect predictions for each era
    percentage_incorrect_by_era = (incorrect_by_era / total_by_era) * 100

    print("\n{} Prediction - Percentage of Incorrect Predictions by Era:\n".format(target_name.title()), percentage_incorrect_by_era)

    # Create a bar plot showing error rates by era
    plt.figure(figsize=(10, 6))  # Create a figure 10 inches wide, 6 inches tall
    percentage_incorrect_by_era.plot(kind='bar')  # Create a bar chart
    plt.title('Percentage of Incorrect {} Predictions by Era'.format(target_name.title()))
    plt.xlabel('Era')
    plt.ylabel('Percentage of Incorrect Predictions (%)')
    plt.xticks(rotation=45)  # Rotate x-axis labels 45 degrees for readability
    plt.tight_layout()       # Adjust spacing to prevent label cutoff
    plt.savefig('incorrect_predictions_by_era_{}.png'.format(target_name))  # Save the plot as a PNG file

    print("\nPlot saved to incorrect_predictions_by_era_{}.png".format(target_name))

# Generate a combined plot for comparison
podium_y_test = results['podium']['y_test']      # True labels for podium prediction
podium_y_pred = results['podium']['y_pred_xgb']  # XGBoost predictions for podium
winner_y_test = results['winner']['y_test']      # True labels for winner prediction
winner_y_pred = results['winner']['y_pred_xgb']  # XGBoost predictions for winner

# Compare model performances
print(\"\\n=== MODEL PERFORMANCE COMPARISON ===\")
# Calculate accuracy by comparing predicted vs actual values
# accuracy_score() returns the fraction of correct predictions (0.0 to 1.0)
podium_accuracy_xgb = accuracy_score(podium_y_test, podium_y_pred)
winner_accuracy_xgb = accuracy_score(winner_y_test, winner_y_pred)
print(\"XGBoost Podium Prediction Accuracy: {:.4f}\".format(podium_accuracy_xgb))
print(\"XGBoost Winner Prediction Accuracy: {:.4f}\".format(winner_accuracy_xgb))

# === PREDICT THE LAST RACE ===
# Predict just the last race using all other data
# This simulates real-world prediction: using all available past data to predict the next race
print("\n\n=== PREDICTING THE LAST RACE (USING ALL OTHER DATA) ===")
try:
    # Train models on all data except the last race, then predict on the last race
    last_race_podium = predict_last_race(df, features, 'podium')  # Predict podium finishers in last race
    last_race_winner = predict_last_race(df, features, 'winner')  # Predict winner in last race

    # Show the predictions for the most important drivers in the last race
    print("\n=== LAST RACE PREDICTIONS SUMMARY ===")
    podium_preds = last_race_podium['results_df']  # Get results DataFrame for podium prediction
    winner_preds = last_race_winner['results_df']  # Get results DataFrame for winner prediction

    print("Podium predictions for last race:")
    # Loop through each row in the podium predictions DataFrame
    # 'iterrows()' allows us to go through each row one by one
    for idx, row in podium_preds.iterrows():
        if row['Predicted_XGB'] == 1:  # If XGBoost predicts podium (1 = podium finish, 0 = not podium)
            # Print the driver name and the probability that XGBoost assigned to the podium outcome
            print("  {}: Podium predicted (XGB prob: {:.3f})".format(row['driver'], row['XGB_Proba_1']))
            
    print("\nWinner predictions for last race:")
    # Loop through each row in the winner predictions DataFrame
    for idx, row in winner_preds.iterrows():
        if row['Predicted_XGB'] == 1:  # If XGBoost predicts win (1 = win, 0 = not win)
            # Print the driver name and the probability that XGBoost assigned to the win outcome
            print("  {}: Winner predicted (XGB prob: {:.3f})".format(row['driver'], row['XGB_Proba_1']))

    # Show the drivers with highest probability of winning
    # 'nlargest(5, 'XGB_Proba_1')' gets the 5 rows with the highest values in the 'XGB_Proba_1' column
    top_winner_contenders = winner_preds.nlargest(5, 'XGB_Proba_1')
    print("\nTop 5 drivers for winning the last race (by XGB probability):")
    for idx, row in top_winner_contenders.iterrows():
        print("  {}: {:.3f}".format(row['driver'], row['XGB_Proba_1']))
except Exception as e:
    print("Error in last race prediction: {}".format(str(e)))