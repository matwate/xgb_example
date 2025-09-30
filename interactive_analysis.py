import pandas as pd
import plotly.graph_objects as go

# --- 1. DATA LOADING and PREPARATION ---
# Define the path to the dataset
data_path = "/home/matwa/.cache/kagglehub/datasets/rohanrao/formula-1-world-championship-1950-2020/versions/24"

# Load the core tables into pandas DataFrames
# Each CSV file becomes a DataFrame with rows and columns like a spreadsheet
races = pd.read_csv(data_path + "/races.csv")       # Race information (year, round, circuit, etc.)
results = pd.read_csv(data_path + "/results.csv")   # Race results (position, points, driver, constructor)
drivers = pd.read_csv(data_path + "/drivers.csv")   # Driver information (first name, last name, etc.)
constructors = pd.read_csv(data_path + "/constructors.csv")  # Constructor information (team names, etc.)

# Merge the DataFrames together using 'merge()' which is like VLOOKUP in Excel
# Each merge joins the data based on matching columns (raceId, driverId, constructorId)
df = results.merge(races, on="raceId", suffixes=('_result', '_race'))      # Join results with race details
df = df.merge(drivers, on="driverId", suffixes=('_result', '_driver'))     # Join with driver details  
df = df.merge(constructors, on="constructorId", suffixes=('_driver', '_constructor'))  # Join with constructor details

# Create a full driver name by combining first and last names
# This concatenates the 'forename' and 'surname' columns with a space
df['driver'] = df['forename'] + ' ' + df['surname']

# Rename a column for clarity
# Change 'name_driver' to 'circuit' and modify the DataFrame in place
df.rename(columns={'name_driver': 'circuit'}, inplace=True)

# --- 2. INTERACTIVE CHART CREATION ---
# Get a list of unique circuit names
# 'unique()' returns all distinct values in the 'circuit' column
circuits = df['circuit'].unique()

# Create an interactive figure using Plotly
fig = go.Figure()

# Add traces (bars) for each circuit, but only make the first one visible initially
# A 'trace' in Plotly is a collection of data points to be plotted together
for circuit in circuits:
    # Filter data for the current circuit
    # This creates a subset of the DataFrame containing only rows where circuit matches the current one
    circuit_df = df[df['circuit'] == circuit]

    # Get top 10 drivers by average points at this circuit
    # '.groupby('driver')['points'].mean()' groups by driver and calculates average points
    # '.nlargest(10)' gets the 10 drivers with the highest average points
    top_drivers = circuit_df.groupby('driver')['points'].mean().nlargest(10)

    # Get top 10 constructors by average points at this circuit
    top_constructors = circuit_df.groupby('name_constructor')['points'].mean().nlargest(10)

    # Add a bar trace for the top drivers at this circuit
    # 'x' is the driver names (index), 'y' is their average points (values)
    # 'visible=(circuit == circuits[0])' makes this trace visible only for the first circuit
    fig.add_trace(
        go.Bar(x=top_drivers.index, y=top_drivers.values, name='Top Drivers', visible=(circuit == circuits[0]),
               marker_color='blue')
    )
    # Add a bar trace for the top constructors at this circuit
    fig.add_trace(
        go.Bar(x=top_constructors.index, y=top_constructors.values, name='Top Constructors', visible=(circuit == circuits[0]),
               marker_color='red')
    )

# Create the dropdown menu for interactivity
# This allows users to select different circuits to view the data for
buttons = []
# 'enumerate()' gives us both the index (i) and value (circuit) as we loop
for i, circuit in enumerate(circuits):
    # Create a visibility array for this circuit
    # Each circuit has 2 traces (drivers and constructors), so we need 2*len(circuits) elements
    visibility = [False] * len(circuits) * 2
    # Make the traces for this circuit visible (2 traces per circuit: drivers and constructors)
    visibility[i*2] = True      # Make the drivers trace visible for this circuit
    visibility[i*2+1] = True    # Make the constructors trace visible for this circuit
    # Add a button for this circuit to the buttons list
    buttons.append(dict(
        label=circuit,  # Text shown on the button
        method='update',  # The method to call when button is clicked (update the chart)
        args=[{'visible': visibility},  # Arguments: set visibility of traces
              {'title': f'Top Drivers and Constructors at {circuit}'}]  # Set the chart title
    ))

# Update the layout to include the dropdown menu
fig.update_layout(
    updatemenus=[
        dict(
            active=0,  # Index of the initially active button (0 = first circuit)
            buttons=buttons,  # List of buttons for the dropdown
            direction="down",  # Direction the menu opens
            pad={"r": 10, "t": 10},  # Padding around the menu
            showactive=True,  # Show which button is currently active
            x=0.1,   # X position of the dropdown (0=left, 1=right)
            xanchor="left",  # How to anchor the dropdown to the x position
            y=1.1,   # Y position of the dropdown (0=bottom, 1=top)
            yanchor="top"    # How to anchor the dropdown to the y position
        )
    ],
    title_text=f'Top Drivers and Constructors at {circuits[0]}',  # Initial chart title
    xaxis_title="Driver / Constructor",  # Label for x-axis
    yaxis_title="Average Points"  # Label for y-axis
)

# --- 3. SAVE THE CHART ---
# Save the interactive chart as an HTML file
# 'write_html()' creates a standalone HTML file that can be opened in any web browser
# The chart will contain all the interactivity (dropdown menu, hover effects, etc.)
fig.write_html("interactive_circuit_analysis.html")

print("Interactive chart saved to interactive_circuit_analysis.html")
