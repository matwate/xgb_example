import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


def engineer_advanced_features(df):
    """
    Creates an enhanced set of features to improve model accuracy for F1 prediction.
    Uses simpler pandas operations to avoid index issues.
    """
    df = df.copy()  # Create a copy to avoid modifying the original DataFrame
    
    # Sort by year, round to ensure temporal order (critical for avoiding data leakage)
    # We sort by year and round but not by driverId within each race to maintain
    # the chronological order of when races actually occurred
    # 'sort_values()' sorts the DataFrame by the specified columns
    # 'reset_index(drop=True)' resets the row index after sorting to be 0, 1, 2, ...
    df = df.sort_values(by=['year', 'round']).reset_index(drop=True)
    
    # Create the driver name column by combining first and last names
    # This concatenates the 'forename' and 'surname' columns with a space in between
    df['driver'] = df['forename'] + ' ' + df['surname']
    
    # Initialize new feature columns with proper dtypes
    # For each driver, we'll track various statistics using cumulative calculations
    df['driver_total_races'] = pd.Series([0] * len(df), dtype='int64', index=df.index)      # Count of races the driver has participated in up to that point
    df['driver_wins'] = pd.Series([0] * len(df), dtype='int64', index=df.index)            # Count of wins for the driver up to that point
    df['driver_podiums'] = pd.Series([0] * len(df), dtype='int64', index=df.index)         # Count of podiums (top 3) for the driver up to that point
    df['driver_avg_finish_pos'] = pd.Series([0.0] * len(df), dtype='float64', index=df.index)  # Average finish position for the driver up to that point
    df['driver_win_rate'] = pd.Series([0.0] * len(df), dtype='float64', index=df.index)    # Win rate (wins/total races) for the driver up to that point
    df['driver_podium_rate'] = pd.Series([0.0] * len(df), dtype='float64', index=df.index) # Podium rate (podiums/total races) for the driver up to that point
    df['driver_points_last_3'] = pd.Series([0.0] * len(df), dtype='float64', index=df.index)    # Average points from last 3 races
    df['driver_avg_grid_last_3'] = pd.Series([df['grid'].mean()] * len(df), dtype='float64', index=df.index)  # Average grid position from last 3 races
    df['driver_consistency'] = pd.Series([10.0] * len(df), dtype='float64', index=df.index)    # A measure of how consistent the driver is
    
    # Similar statistics for constructors (teams)
    df['constructor_total_races'] = pd.Series([0] * len(df), dtype='int64', index=df.index)      # Count of races the constructor has participated in up to that point
    df['constructor_wins'] = pd.Series([0] * len(df), dtype='int64', index=df.index)         # Count of wins for the constructor up to that point
    df['constructor_podiums'] = pd.Series([0] * len(df), dtype='int64', index=df.index)      # Count of podiums for the constructor up to that point
    df['constructor_avg_finish_pos'] = pd.Series([0.0] * len(df), dtype='float64', index=df.index)  # Average finish position for the constructor up to that point
    df['constructor_win_rate'] = pd.Series([0.0] * len(df), dtype='float64', index=df.index) # Win rate for the constructor up to that point
    df['constructor_podium_rate'] = pd.Series([0.0] * len(df), dtype='float64', index=df.index) # Podium rate for the constructor up to that point
    df['constructor_points_avg_last_5'] = pd.Series([0.0] * len(df), dtype='float64', index=df.index)  # Average points from last 5 races for the constructor
    
    # Performance at specific circuits
    df['driver_circuit_avg_finish'] = pd.Series([20.0] * len(df), dtype='float64', index=df.index)  # Driver's average finish at specific circuit
    df['driver_circuit_avg_grid'] = pd.Series([df['grid'].mean()] * len(df), dtype='float64', index=df.index)  # Driver's average grid at specific circuit
    df['driver_circuit_podiums'] = pd.Series([0] * len(df), dtype='int64', index=df.index)   # Count of podiums at this specific circuit for the driver
    df['constructor_circuit_avg_finish'] = pd.Series([20.0] * len(df), dtype='float64', index=df.index)  # Constructor's average finish at specific circuit
    df['constructor_circuit_podiums'] = pd.Series([0] * len(df), dtype='int64', index=df.index) # Count of podiums at this specific circuit for the constructor
    
    # Other features (avoiding data leakage)
    # removed grid_position_diff which used future position data
    df['season_progress'] = pd.Series([0.0] * len(df), dtype='float64', index=df.index)      # How far through the season we are (0 to 1)
    df['driver_age'] = pd.Series([0] * len(df), dtype='int64', index=df.index)              # Age of the driver during the race
    df['days_since_last_race'] = pd.Series([0.0] * len(df), dtype='float64', index=df.index)  # Days since the driver's last race
    df['prev_race_finish'] = pd.Series([20.0] * len(df), dtype='float64', index=df.index)   # Where the driver finished in their previous race
    df['prev_race_grid'] = pd.Series([df['grid'].mean()] * len(df), dtype='float64', index=df.index)  # Grid position in previous race
    df['prev_race_points'] = pd.Series([0.0] * len(df), dtype='float64', index=df.index)    # Points earned in previous race
    df['recent_form_points'] = pd.Series([0.0] * len(df), dtype='float64', index=df.index)  # Average points from recent races
    df['recent_form_finish'] = pd.Series([20.0] * len(df), dtype='float64', index=df.index) # Average finish position from recent races
    df['recent_good_positions'] = pd.Series([0.0] * len(df), dtype='float64', index=df.index)  # Number of recent races finishing in top 5
    
    # Calculate features using loops - less efficient but more reliable
    # For each unique driver ID, calculate cumulative statistics up to each race
    for driver_id in df['driverId'].unique():
        # Create a boolean mask to select only rows for this driver
        # This returns True for rows where driverId matches the current driver_id
        driver_mask = df['driverId'] == driver_id
        # Get only the data for this specific driver, sorted chronologically
        driver_data = df[driver_mask].sort_values(['year', 'round'])
        
        # Calculate cumulative stats for this driver
        cumsum_positions = driver_data['position'].cumsum()  # Not used in final features but shows cumulative concept
        # Create a series counting from 1 to the number of races for this driver
        cumcount = pd.Series(range(1, len(driver_data) + 1), index=driver_data.index)
        
        # Calculate wins and podiums using cumulative sum, then shift to avoid data leakage
        # '(driver_data['position'] == 1).cumsum()' creates 1s where position is 1, then cumulatively sums them
        # '.shift(1, fill_value=0)' moves all values down by 1 row (so we use stats from BEFORE the current race)
        wins = (driver_data['position'] == 1).cumsum().shift(1, fill_value=0)
        podiums = (driver_data['position'] <= 3).cumsum().shift(1, fill_value=0)
        
        # Update the main dataframe with calculated values for this driver
        # '.loc[mask, column]' selects specific rows and assigns values to the specified column
        df.loc[driver_mask, 'driver_total_races'] = cumcount  # Total races up to (but not including) current race
        df.loc[driver_mask, 'driver_wins'] = wins             # Wins up to (but not including) current race
        df.loc[driver_mask, 'driver_podiums'] = podiums       # Podiums up to (but not including) current race
        df.loc[driver_mask, 'driver_win_rate'] = (wins / cumcount)      # Win rate up to current race
        df.loc[driver_mask, 'driver_podium_rate'] = (podiums / cumcount)  # Podium rate up to current race
        
        # Calculate average finish position (with shift to avoid data leakage)
        # This is more complex because mean() of previous races needs to be calculated step by step
        if len(driver_data) > 1:
            # Create an empty Series to store average finish positions
            avg_finish = pd.Series(dtype=float, index=driver_data.index)
            for i in range(len(driver_data)):
                if i == 0:
                    avg_finish.iloc[i] = 0  # Placeholder for first race (no previous data)
                else:
                    # Get all positions from races before the current one
                    # '.iloc[:i]' gets rows from 0 to i-1 (previous races only)
                    prev_positions = driver_data['position'].iloc[:i]
                    avg_finish.iloc[i] = prev_positions.mean()  # Calculate mean of previous race positions
            # Fill the main dataframe with calculated average finish positions
            df.loc[driver_mask, 'driver_avg_finish_pos'] = avg_finish.fillna(0)
    
    # Calculate features for each constructor (team) using the same approach
    for constructor_id in df['constructorId'].unique():
        # Create a boolean mask to select only rows for this constructor
        constructor_mask = df['constructorId'] == constructor_id
        # Get only the data for this specific constructor, sorted chronologically
        constructor_data = df[constructor_mask].sort_values(['year', 'round'])
        
        # Calculate cumulative stats for this constructor
        # Similar to driver stats, but for the constructor/teams
        wins = (constructor_data['position'] == 1).cumsum().shift(1, fill_value=0)           # Wins for this constructor
        podiums = (constructor_data['position'] <= 3).cumsum().shift(1, fill_value=0)        # Podiums for this constructor
        cumcount = pd.Series(range(1, len(constructor_data) + 1), index=constructor_data.index)  # Total races for this constructor
        
        # Update the main dataframe with calculated values for this constructor
        df.loc[constructor_mask, 'constructor_total_races'] = cumcount  # Total races for constructor up to current race
        df.loc[constructor_mask, 'constructor_wins'] = wins             # Wins for constructor up to current race
        df.loc[constructor_mask, 'constructor_podiums'] = podiums       # Podiums for constructor up to current race
        df.loc[constructor_mask, 'constructor_win_rate'] = (wins / cumcount)      # Win rate for constructor
        df.loc[constructor_mask, 'constructor_podium_rate'] = (podiums / cumcount)  # Podium rate for constructor
        
        # Calculate rolling averages for recent performance (last 5 races)
        # '.shift(1)' shifts values down by 1 (to avoid using current race data)
        # '.rolling(window=5, min_periods=1).mean()' calculates a moving average over the last 5 values
        points_rolling = constructor_data['points'].shift(1).rolling(window=5, min_periods=1).mean()
        df.loc[constructor_mask, 'constructor_points_avg_last_5'] = points_rolling.fillna(0)  # Fill missing values with 0
    
    # Calculate circuit-specific features for each driver
    # This creates features that track how well a driver performs at specific circuits historically
    # df[['driverId', 'circuitId']].drop_duplicates() gets unique combinations of driver and circuit
    for (driver_id, circuit_id) in df[['driverId', 'circuitId']].drop_duplicates().values:
        # Create a boolean mask for this specific driver-circuit combination
        # '&' combines two conditions (both must be true)
        mask = (df['driverId'] == driver_id) & (df['circuitId'] == circuit_id)
        # Get data for this driver at this specific circuit, sorted chronologically
        circuit_data = df[mask].sort_values(['year', 'round'])
        
        if len(circuit_data) > 1:
            # Create empty Series to store circuit-specific stats
            avg_finish = pd.Series(dtype=float, index=circuit_data.index)  # Average finish position at this circuit
            avg_grid = pd.Series(dtype=float, index=circuit_data.index)    # Average grid position at this circuit
            podiums = pd.Series(dtype=float, index=circuit_data.index)     # Count of podiums at this circuit
            
            for i in range(len(circuit_data)):
                if i == 0:
                    # For the first race at this circuit, use default values
                    avg_finish.iloc[i] = 20  # Default average finish
                    avg_grid.iloc[i] = df['grid'].mean()  # Average grid position across all races
                    podiums.iloc[i] = 0      # 0 podiums before first race
                else:
                    # Calculate stats from previous races at this circuit
                    # '.iloc[:i]' gets all rows from start up to (but not including) current row
                    prev_positions = circuit_data['position'].iloc[:i]  # Previous positions at this circuit
                    prev_grids = circuit_data['grid'].iloc[:i]          # Previous grid positions at this circuit
                    # Count how many previous races resulted in podiums (position <= 3)
                    podiums_count = (prev_positions <= 3).sum()
                    
                    # Calculate averages based on previous races at this circuit
                    avg_finish.iloc[i] = prev_positions.mean()
                    avg_grid.iloc[i] = prev_grids.mean()
                    podiums.iloc[i] = podiums_count
            
            # Update the main dataframe with calculated circuit-specific features
            df.loc[mask, 'driver_circuit_avg_finish'] = avg_finish.fillna(20)
            df.loc[mask, 'driver_circuit_avg_grid'] = avg_grid.fillna(df['grid'].mean())
            df.loc[mask, 'driver_circuit_podiums'] = podiums.fillna(0)
    
    # Calculate circuit-specific features for constructors
    # Similar to driver circuit features, but for how well constructors perform at specific circuits
    for (constructor_id, circuit_id) in df[['constructorId', 'circuitId']].drop_duplicates().values:
        # Create a boolean mask for this specific constructor-circuit combination
        mask = (df['constructorId'] == constructor_id) & (df['circuitId'] == circuit_id)
        # Get data for this constructor at this specific circuit, sorted chronologically
        circuit_data = df[mask].sort_values(['year', 'round'])
        
        if len(circuit_data) > 1:
            # Create empty Series to store circuit-specific stats for this constructor
            avg_finish = pd.Series(dtype=float, index=circuit_data.index)  # Average finish position at this circuit
            podiums = pd.Series(dtype=float, index=circuit_data.index)     # Count of podiums at this circuit
            
            for i in range(len(circuit_data)):
                if i == 0:
                    # For the first race at this circuit, use default values
                    avg_finish.iloc[i] = 20  # Default average finish
                    podiums.iloc[i] = 0      # 0 podiums before first race at this circuit
                else:
                    # Calculate stats from previous races at this circuit
                    # '.iloc[:i]' gets all rows from start up to (but not including) current row
                    prev_positions = circuit_data['position'].iloc[:i]  # Previous positions at this circuit
                    # Count how many previous races resulted in podiums (position <= 3)
                    podiums_count = (prev_positions <= 3).sum()
                    
                    # Calculate average based on previous races at this circuit
                    avg_finish.iloc[i] = prev_positions.mean()
                    podiums.iloc[i] = podiums_count
            
            # Update the main dataframe with calculated circuit-specific features for constructor
            df.loc[mask, 'constructor_circuit_avg_finish'] = avg_finish.fillna(20)
            df.loc[mask, 'constructor_circuit_podiums'] = podiums.fillna(0)
    
    # Time-based features
    # Convert the 'date' string column to pandas datetime format for time calculations
    df['race_date'] = pd.to_datetime(df['date'])
    # Calculate time since last race for each driver
    # For each driver, find the difference in days between consecutive races
    for driver_id in df['driverId'].unique():
        # Create a boolean mask for this specific driver
        driver_mask = df['driverId'] == driver_id
        # Calculate the time difference between consecutive races for this driver
        # '.diff()' calculates the difference between current and previous value
        # '.dt.days' extracts the number of days from the time difference
        df.loc[driver_mask, 'days_since_last_race'] = df.loc[driver_mask, 'race_date'].diff().dt.days.fillna(0)
        
    # Calculate driver age if the column exists in the original data
    # 'dob' stands for date of birth
    if 'dob' in df.columns:
        df['driver_date'] = pd.to_datetime(df['dob'])  # Convert birth date to datetime
        # Calculate age by subtracting birth date from race date, then converting to years
        # '(race_date - driver_date)' gives time difference, '.dt.days' gets days, dividing by 365.25 converts to years
        df['driver_age'] = ((df['race_date'] - df['driver_date']).dt.days / 365.25).astype(int)
    else:
        df['driver_age'] = 0  # Default value if date of birth column doesn't exist
    
    # Lag features (previous race performance)
    # These features contain information from the driver's previous races (not the current one)
    for driver_id in df['driverId'].unique():
        # Create a boolean mask for this specific driver
        driver_mask = df['driverId'] == driver_id
        # Get data for this driver, sorted chronologically
        driver_data = df[driver_mask].sort_values(['year', 'round'])
        
        # Get previous race values using shift(1) - moves all values down by 1 row
        # This ensures we're using data from before the current race (no data leakage)
        prev_positions = driver_data['position'].shift(1).fillna(20)      # Previous finish position (fill missing with 20)
        prev_grids = driver_data['grid'].shift(1).fillna(df['grid'].mean())  # Previous grid position (fill missing with average)
        prev_points = driver_data['points'].shift(1).fillna(0)           # Previous points (fill missing with 0)
        
        # Update the main dataframe with previous race performance
        df.loc[driver_mask, 'prev_race_finish'] = prev_positions
        df.loc[driver_mask, 'prev_race_grid'] = prev_grids
        df.loc[driver_mask, 'prev_race_points'] = prev_points
        
        # Recent form (rolling averages) - performance in last few races
        # Use shift(1) first to ensure we don't include current race data
        recent_points = driver_data['points'].shift(1).rolling(window=5, min_periods=1).mean().fillna(0)  # Avg points in last 5 races
        recent_finish = driver_data['position'].shift(1).rolling(window=5, min_periods=1).mean().fillna(20)  # Avg finish in last 5 races
        # '.apply(lambda x: ...)' applies a custom function to each rolling window
        # This counts how many of the last 3 races had good positions (top 5)
        recent_good_pos = driver_data['position'].shift(1).rolling(window=3, min_periods=1).apply(lambda x: (x <= 5).sum() if len(x) > 0 else 0).fillna(0)
        
        # Update the main dataframe with recent form features
        df.loc[driver_mask, 'recent_form_points'] = recent_points
        df.loc[driver_mask, 'recent_form_finish'] = recent_finish
        df.loc[driver_mask, 'recent_good_positions'] = recent_good_pos
    
    # Calculate season progress
    # This feature shows how far through the season we are (0 = beginning, 1 = end)
    for year in df['year'].unique():
        # Create a boolean mask for this specific year
        year_mask = df['year'] == year
        # Calculate what percentile the current round is within that year
        # 'rank(pct=True)' calculates the rank as a percentage (0 to 1)
        # For example: if there are 10 rounds in a season, round 5 would be 50% through the season
        df.loc[year_mask, 'season_progress'] = df.loc[year_mask, 'round'].rank(pct=True)
    
    # Fill any remaining NaN values
    # Use medians of numeric columns to fill missing values (more robust than mean)
    df = df.fillna(df.median(numeric_only=True))
    
    # Create categorical feature from grid position
    # 'pd.cut()' divides the 'grid' column into bins and assigns labels
    # Bins: [0, 4) = Front row (grid positions 1-4), [4, 10) = Top third (5-10), etc.
    df['grid_position_category'] = pd.cut(df['grid'], bins=[0, 4, 10, 20, float('inf')], 
                                         labels=['Front_row', 'Top_third', 'Mid_grid', 'Back'])
    
    # --- ENGINEERING THE TARGETS ---
    # Create binary target variables for classification
    # 'apply()' applies a function to each element in the series
    # For podium: 1 if position <= 3 (top 3), 0 otherwise
    df['podium'] = df['position'].apply(lambda x: 1 if x <= 3 else 0)
    # For winner: 1 if position == 1 (winner), 0 otherwise  
    df['winner'] = df['position'].apply(lambda x: 1 if x == 1 else 0)
    
    return df


def select_features_for_model():
    """
    Returns the list of feature columns to use in the model.
    These are all the columns that will be used as input to the machine learning algorithms.
    """
    features = [
        # Grid position (where the driver started the race)
        # Lower numbers mean better starting position (1 = pole position)
        'grid',
        
        # Driver experience and performance metrics
        'driver_total_races',          # How many races the driver has participated in up to this point
        'driver_wins',                 # Number of wins the driver has up to this point
        'driver_podiums',              # Number of podium finishes the driver has up to this point
        'driver_avg_finish_pos',       # Average finishing position of the driver up to this point
        'driver_win_rate',             # Fraction of races won (wins / total races)
        'driver_podium_rate',          # Fraction of races with podium finishes (podiums / total races)
        'driver_points_last_3',        # Average points from the last 3 races
        'driver_avg_grid_last_3',      # Average grid position from the last 3 races
        'driver_consistency',          # A measure of how consistent the driver's performance is
        
        # Constructor (team) performance metrics
        'constructorId',               # ID of the team the driver is racing for
        'constructor_total_races',     # How many races the constructor has participated in up to this point
        'constructor_wins',            # Number of wins for the constructor up to this point
        'constructor_podiums',         # Number of podiums for the constructor up to this point
        'constructor_avg_finish_pos',  # Average finishing position of the constructor up to this point
        'constructor_win_rate',        # Fraction of races won by the constructor
        'constructor_podium_rate',     # Fraction of races with podiums for the constructor
        'constructor_points_avg_last_5', # Average points from the last 5 races for the constructor
        
        # Track-specific performance metrics
        'driver_circuit_avg_finish',    # Driver's average finish position at this specific circuit
        'driver_circuit_avg_grid',      # Driver's average grid position at this specific circuit
        'driver_circuit_podiums',       # Number of podiums driver has achieved at this circuit
        'constructor_circuit_avg_finish', # Constructor's average finish position at this circuit
        'constructor_circuit_podiums',    # Number of podiums constructor has achieved at this circuit
        
        # Race-specific features
        'season_progress',             # How far through the season this race is (0 = beginning, 1 = end)
        
        # Driver characteristics
        'driver_age',                  # Age of the driver during the race
        'days_since_last_race',        # Days since this driver's last race
        
        # Lag features (performance in the driver's previous race)
        'prev_race_finish',            # Where the driver finished in their previous race
        'prev_race_grid',              # Grid position in the driver's previous race
        'prev_race_points',            # Points earned in the driver's previous race
        
        # Momentum features (recent performance trends)
        'recent_form_points',          # Average points from recent races
        'recent_form_finish',          # Average finish position from recent races
        'recent_good_positions',       # Number of recent races finishing in top 5
        
        # Categorical features (if properly encoded)
        # Note: These would need to be one-hot encoded or label encoded before training
        # For example, grid_position_category becomes multiple binary columns like Front_row, Top_third, etc.
    ]
    
    return features


def encode_categorical_features(df, features_list):
    """
    Encode categorical features for the model.
    Machine learning models work with numbers, not text, so we need to convert text categories to numbers.
    One-hot encoding creates binary columns for each category.
    """
    df_encoded = df.copy()
    
    # One-hot encode categorical features
    # This converts a text column like 'Front_row', 'Top_third', etc. into multiple binary columns
    categorical_features = ['grid_position_category']
    for cat_feature in categorical_features:
        if cat_feature in df_encoded.columns:
            # 'pd.get_dummies()' creates binary columns for each unique value in the categorical column
            # 'prefix=cat_feature' adds the original feature name as a prefix to the new columns
            # For example: 'grid_position_category_Front_row', 'grid_position_category_Top_third', etc.
            dummies = pd.get_dummies(df_encoded[cat_feature], prefix=cat_feature)
            # Concatenate the dummy columns to the original DataFrame
            df_encoded = pd.concat([df_encoded, dummies], axis=1)
            # Add the names of the new dummy columns to our features list
            features_list.extend(dummies.columns.tolist())
    
    return df_encoded, features_list