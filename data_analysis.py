# data_analysis.py
"""
Analyzing Data with Pandas and Visualizing Results with Matplotlib

Assignment Tasks:
1. Load and Explore Dataset
2. Basic Data Analysis
3. Data Visualization
"""

# === Import libraries ===
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Enable seaborn style for cleaner plots
sns.set(style="whitegrid")

# === Task 1: Load and Explore the Dataset ===
try:
    # Load the Iris dataset from sklearn
    from sklearn import datasets
    iris = datasets.load_iris()
    
    # Convert to pandas DataFrame
    df = pd.DataFrame(
        data=iris.data,
        columns=[name.replace(" (cm)", "").replace(" ", "_") for name in iris.feature_names]
    )
    df["species"] = pd.Categorical.from_codes(iris.target, iris.target_names)

    print("✅ Dataset loaded successfully. Shape:", df.shape)

except FileNotFoundError:
    print("❌ Dataset not found. Please check the file path.")
    exit()

# Display first 5 rows
print("\n--- First 5 Rows ---")
print(df.head())

# Display structure of dataset
print("\n--- Dataset Info ---")
print(df.info())

# Check missing values
print("\n--- Missing Values ---")
print(df.isnull().sum())

# Clean missing values (if any)
if df.isnull().values.any():
    # Fill numeric columns with median
    for col in df.select_dtypes(include=[np.number]).columns:
        df[col].fillna(df[col].median(), inplace=True)
    # Drop rows with missing categorical values
    df.dropna(inplace=True)
    print("✅ Missing values cleaned.")
else:
    print("No missing values found.")

# === Task 2: Basic Data Analysis ===
print("\n--- Basic Statistics ---")
print(df.describe())

# Group by species and compute mean of numeric columns
print("\n--- Mean values grouped by species ---")
print(df.groupby("species").mean())

# Quick findings (as text output)
print("\n--- Observations ---")
print("1. Petal length and width vary significantly across species.")
print("2. Sepal measurements overlap more between species.")
print("3. Versicolor species typically falls between Setosa and Virginica in size.")

# === Task 3: Data Visualization ===

# 1. Line Chart: sepal_length trend across rows
plt.figure(figsize=(8,5))
plt.plot(df.index, df["sepal_length"], label="Sepal Length", color="blue")
plt.title("Line Chart: Sepal Length Trend (by Row Index)")
plt.xlabel("Index")
plt.ylabel("Sepal Length")
plt.legend()
plt.savefig("line_chart_sepal_length.png")
plt.close()

# 2. Bar Chart: average petal length per species
plt.figure(figsize=(8,5))
sns.barplot(x="species", y="petal_length", data=df, estimator=np.mean, palette="Set2")
plt.title("Bar Chart: Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length")
plt.savefig("bar_chart_petal_length.png")
plt.close()

# 3. Histogram: sepal length distribution
plt.figure(figsize=(8,5))
plt.hist(df["sepal_length"], bins=15, color="green", edgecolor="black")
plt.title("Histogram: Distribution of Sepal Length")
plt.xlabel("Sepal Length")
plt.ylabel("Frequency")
plt.savefig("histogram_sepal_length.png")
plt.close()

# 4. Scatter Plot: sepal length vs petal length, colored by species
plt.figure(figsize=(8,5))
sns.scatterplot(x="sepal_length", y="petal_length", hue="species", data=df, palette="Set1")
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length")
plt.ylabel("Petal Length")
plt.legend(title="Species")
plt.savefig("scatterplot_sepal_vs_petal.png")
plt.close()

print("\n✅ Visualizations saved as PNG files:")
print(" - line_chart_sepal_length.png")
print(" - bar_chart_petal_length.png")
print(" - histogram_sepal_length.png")
print(" - scatterplot_sepal_vs_petal.png")

print("\n🎉 Assignment completed successfully.")
