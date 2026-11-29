print("NIFTY 50 Explainable AI Project")
print("Python environment is working fine!")

import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
import yfinance as yf

print("All libraries are imported successfully!")

ticker = "^NSEI"

# Download historical data
data = yf.download(
    ticker,
    start="2016-01-01",
    end="2026-01-01",
    interval="1d",
    auto_adjust=False
)

# Display the first 5 rows
print(data.head())

# Display the last 5 rows
print(data.tail())

# Dataset information
print("\nDataset Information:")
print(data.info())

from pathlib import Path

# Find the project root directory
project_root = Path(__file__).resolve().parents[1]

# Create the raw data folder
raw_data_folder = project_root / "data" / "raw"
raw_data_folder.mkdir(parents=True, exist_ok=True)

# Define the file path
file_path = raw_data_folder / "nifty50_historical_data.csv"

# Save the dataset
data.to_csv(file_path)

print("\nDataset saved successfully!")
print(f"File location: {file_path}")
