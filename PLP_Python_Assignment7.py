# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset with error handling
try:
    from sklearn.datasets import load_iris
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)
    
    print("Dataset loaded successfully!")

except FileNotFoundError:
    print("Error: File not found. Please check the file path.")
except Exception as e:
    print("An error occurred while loading the dataset:", e)

# Explore the dataset
print("\nFirst 5 rows of the dataset:")
print(df.head())

print("\nDataset info:")
print(df.info())

print("\nCheck for missing values:")
print(df.isnull().sum())

# Clean the dataset (if missing values exist)
df.fillna(df.mean(numeric_only=True), inplace=True)
df['species'].fillna(df['species'].mode()[0], inplace=True)

# Basic Data Analysis
print("\nBasic statistics of numerical columns:")
print(df.describe())

grouped = df.groupby('species').mean()
print("\nMean of numerical columns grouped by species:")
print(grouped)

# Data Visualization

sns.set(style="whitegrid")

# 1. Line Chart: Trends of Sepal Length over index (just for illustration)
plt.figure(figsize=(8,5))
for sp in df['species'].unique():
    subset = df[df['species'] == sp]
    plt.plot(subset.index, subset['sepal length (cm)'], label=sp)
plt.title("Sepal Length Trend by Species")
plt.xlabel("Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar Chart: Average Petal Length per species
plt.figure(figsize=(6,4))
sns.barplot(x=grouped.index, y=grouped['petal length (cm)'])
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.show()

# 3. Histogram: Distribution of Sepal Width
plt.figure(figsize=(6,4))
sns.histplot(df['sepal width (cm)'], bins=10, kde=True, color='skyblue')
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot: Sepal Length vs Petal Length
plt.figure(figsize=(6,4))
sns.scatterplot(data=df, x='sepal length (cm)', y='petal length (cm)', hue='species', palette='deep')
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title='Species')
plt.show()

# Observations (Example)
print("\nObservations:")
print("- Setosa species generally has smaller petal lengths than Versicolor and Virginica.")
print("- Sepal width shows a roughly normal distribution.")
print("- Sepal length and petal length are positively correlated across species.")
