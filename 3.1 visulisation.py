# -*- coding: utf-8 -*-
"""
Created on Sat Oct 25 20:29:00 2025

@author: Xy
"""


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Read data
file_path = r"data subset1.csv"
data = pd.read_csv(file_path)

print("Data shape:", data.shape)
print("Column names:", data.columns.tolist())

# Use new variable combination
selected_columns = {
    'gini': 'Gini index (World Bank estimate) - SI.POV.GINI',
    'gdp': 'GDP (current US$) - NY.GDP.MKTP.CD',
    'gross savings': 'Gross savings (% of GDP) - NY.GNS.ICTR.ZS',
    'income': 'Income Classification (World Bank Definition)',
    'renewable': 'Renewable energy consumption (% of total final energy consumption) - EG.FEC.RNEW.ZS',
    'as1': 'Adjusted savings: particulate emission damage (% of GNI) - NY.ADJ.DPEM.GN.ZS',
    'as2':'Adjusted savings: carbon dioxide damage (% of GNI) - NY.ADJ.DCO2.GN.ZS'
}


# Check if new variables exist
print("\nChecking new variables:")
for key, col in selected_columns.items():
    exists = col in data.columns
    print(f"{key}: {col} - {'Exists' if exists else 'Missing'}")

# Data preprocessing
data_clean = data[list(selected_columns.values())].dropna()
print(f"\nCleaned data size: {len(data_clean)}")
print(f"Original data size: {len(data)}")
print(f"Removed missing rows: {len(data) - len(data_clean)}")

# View distribution of new variables
plt.figure(figsize=(15, 10))

plt.subplot(2, 3, 1)
plt.hist(data_clean[selected_columns['gini']].dropna(), bins=50, alpha=0.7, color='skyblue')
plt.xlabel('Gini Index')
plt.ylabel('Frequency')
plt.title('Gini Index Distribution')

plt.subplot(2, 3, 2)
plt.hist(data_clean[selected_columns['gdp']].dropna(), bins=50, alpha=0.7, color='skyblue')
plt.xlabel('GDP')
plt.ylabel('Frequency')
plt.title('GDP Distribution')

plt.subplot(2, 3, 3)
plt.hist(data_clean[selected_columns['gross savings']], bins=50, alpha=0.7, color='skyblue')
plt.xlabel('Gross Savings')
plt.ylabel('Frequency')
plt.title('Gross Savings Distribution')

plt.subplot(2, 3, 4)
plt.hist(data_clean[selected_columns['as1']], bins=50, alpha=0.7, color='skyblue')
plt.xlabel('AS1')
plt.ylabel('Frequency')
plt.title('AS1 Distribution')

plt.subplot(2, 3, 5)
plt.hist(data_clean[selected_columns['as2']], bins=50, alpha=0.7, color='skyblue')
plt.xlabel('AS2')
plt.ylabel('Frequency')
plt.title('AS2 Distribution')

plt.subplot(2, 3, 6)
income_counts = data_clean[selected_columns['income']].value_counts()
plt.bar(income_counts.index, income_counts.values, color='skyblue')
plt.xticks(rotation=45)
plt.title('Income Level Distribution')

plt.figure(figsize=(8, 6))
plt.hist(data_clean[selected_columns['renewable']], bins=50, alpha=0.7, color='skyblue')
plt.xlabel('Renewable Energy Consumption')
plt.ylabel('Frequency')
plt.title('Figure 3. Target Variable Distribution')

plt.tight_layout()
plt.show()