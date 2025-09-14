# TASK1: Upload and Load Dataset

from google.colab import files
import pandas as pd

# One choose file when prompted
print("Please upload your dataset CSV file...")
uploaded = files.upload()

# Loads dataset 
df = pd.read_csv("diabetes_binary_health_indicators_BRFSS2015.csv")

# Preview dataset
print("\n First 5 rows of the dataset:")
display(df.head())



# TASK 2: Explore Dataset

print("\n Dataset Info:")
df.info()

print("\nMissing values per column:")
print(df.isnull().sum())

print("\n Summary statistics:")
display(df.describe())

# TASK 3: Clean Dataset
# DropS missing values if any
df = df.dropna()
print(f"\n Dataset shape after cleaning: {df.shape}")

# TASK 4:  Analysis
# Average BMI by Diabetes Status
avg_bmi = df.groupby("Diabetes_binary")["BMI"].mean()
print("\n Average BMI by Diabetes Status:")
print(avg_bmi)

# Average Physical Health days by Sex
avg_health = df.groupby("Sex")["PhysHlth"].mean()
print("\n Average Physical Health Days by Sex:")
print(avg_health)

# TASK 5: Visualizations
import matplotlib.pyplot as plt

#  Line Chart: Average BMI by Age
df.groupby("Age")["BMI"].mean().plot(kind="line", marker="o", figsize=(8,5))
plt.title("Average BMI by Age Group")
plt.xlabel("Age Group")
plt.ylabel("Average BMI")
plt.grid(True)
plt.show()

#  Bar Chart: Average BMI by Diabetes Status
avg_bmi.plot(kind="bar", color=["green","red"], figsize=(6,4))
plt.title("Average BMI by Diabetes Status")
plt.xlabel("Diabetes (0 = No, 1 = Yes)")
plt.ylabel("Average BMI")
plt.show()

#  Histogram: Distribution of BMI
df["BMI"].plot(kind="hist", bins=30, edgecolor="black", figsize=(8,5))
plt.title("Distribution of BMI")
plt.xlabel("BMI")
plt.ylabel("Frequency")
plt.show()

#  Scatter Plot: BMI vs Physical Health
plt.figure(figsize=(8,5))
plt.scatter(df["BMI"], df["PhysHlth"], alpha=0.3)
plt.title("BMI vs. Physical Health Days")
plt.xlabel("BMI")
plt.ylabel("Physical Health (days)")
plt.show()


# TASK 6: OBSERVATIONS
"""
I USED THIS DATASET FROM kaggle
https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset?resource=download

BMI by Age Group – Average BMI rises steadily from younger groups,
 peaking in middle age, and then declines in older groups. 
 This suggests that middle-aged adults are more prone to higher BMI levels.

BMI by Diabetes Status – Individuals with diabetes have a noticeably 
higher average BMI than those without, highlighting a strong link between 
obesity and diabetes risk.

BMI Distribution – The BMI distribution is skewed toward overweight
 and obese ranges (25–35), with relatively few individuals in the normal 
 or extremely high categories.
 """





