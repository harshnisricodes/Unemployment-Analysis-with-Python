
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
data = pd.read_csv("dataset/Unemployment in India.csv")

# Display original dataset shape
print("Original Dataset Shape:", data.shape)

# Remove unwanted spaces from column names
data.columns = data.columns.str.strip()

# Remove leading and trailing spaces from text values
data["Date"] = data["Date"].str.strip()
data["Region"] = data["Region"].str.strip()
data["Frequency"] = data["Frequency"].str.strip()
data["Area"] = data["Area"].str.strip()

# Remove rows containing missing values
data = data.dropna()

# Convert Date column into datetime format
data["Date"] = pd.to_datetime(
    data["Date"],
    format="%d-%m-%Y",
    errors="coerce"
)

# Remove rows with invalid dates
data = data.dropna(subset=["Date"])

# Sort dataset by date
data = data.sort_values("Date")

# Display cleaned dataset
print("\nCleaned Dataset:")
print(data.head())

# Display cleaned dataset information
print("\nCleaned Dataset Information:")
data.info()

# Check missing values after cleaning
print("\nMissing Values After Cleaning:")
print(data.isnull().sum())

# Display final dataset shape
print("\nFinal Dataset Shape:")
print(data.shape)

print("\nDate Range:")
print(data["Date"].min(), "to", data["Date"].max())


# Exploratory Data Analysis

# Overall Unemployment Rate Distribution
plt.figure(figsize=(10, 5))

sns.histplot(
    data["Estimated Unemployment Rate (%)"],
    bins=20,
    kde=True
)

plt.title("Distribution of Unemployment Rate in India")
plt.xlabel("Unemployment Rate (%)")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()


# Monthly Unemployment Trend Analysis

# Calculate monthly average unemployment rate
monthly_data = data.groupby(
    data["Date"].dt.to_period("M")
)["Estimated Unemployment Rate (%)"].mean()

# Convert monthly periods to timestamps
monthly_data.index = monthly_data.index.to_timestamp()

# Plot monthly unemployment trend
plt.figure(figsize=(12, 6))

plt.plot(
    monthly_data.index,
    monthly_data.values,
    marker="o",
    linewidth=2
)

plt.title("Monthly Unemployment Rate Trend in India")
plt.xlabel("Month")
plt.ylabel("Average Unemployment Rate (%)")

plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()
plt.show()


# COVID-19 Impact Analysis

# Divide data into Pre-COVID and COVID periods
data["Period"] = np.where(
    data["Date"] < pd.Timestamp("2020-03-01"),
    "Pre-COVID",
    "COVID Period"
)

# Calculate average unemployment rate
covid_data = data.groupby("Period")[
    "Estimated Unemployment Rate (%)"
].mean()

# Display comparison
print("\nCOVID-19 Impact Analysis:")
print(covid_data.round(2))

# Visualize comparison
plt.figure(figsize=(8, 5))

sns.barplot(
    x=covid_data.index,
    y=covid_data.values
)

plt.title("Unemployment Rate: Pre-COVID vs COVID Period")
plt.xlabel("Period")
plt.ylabel("Average Unemployment Rate (%)")

plt.tight_layout()
plt.show()


# Rural vs Urban Unemployment Analysis

# Calculate average unemployment rate by area
area_data = data.groupby("Area")[
    "Estimated Unemployment Rate (%)"
].mean()

# Display results
print("\nRural vs Urban Unemployment Rate:")
print(area_data.round(2))

# Create bar chart
plt.figure(figsize=(8, 5))

sns.barplot(
    x=area_data.index,
    y=area_data.values
)

plt.title("Rural vs Urban Unemployment Rate")
plt.xlabel("Area")
plt.ylabel("Average Unemployment Rate (%)")

plt.tight_layout()
plt.show()


# State-wise Unemployment Analysis

# Calculate average unemployment rate for each region
state_data = data.groupby("Region")[
    "Estimated Unemployment Rate (%)"
].mean().sort_values(ascending=False)

# Display top 10 regions
print("\nTop 10 Regions with Highest Unemployment Rates:")
print(state_data.head(10).round(2))

# Display bottom 10 regions
print("\nTop 10 Regions with Lowest Unemployment Rates:")
print(state_data.tail(10).round(2))

# Visualize top 10 regions
plt.figure(figsize=(12, 6))

sns.barplot(
    x=state_data.head(10).values,
    y=state_data.head(10).index
)

plt.title("Top 10 Regions with Highest Unemployment Rates")
plt.xlabel("Average Unemployment Rate (%)")
plt.ylabel("Region")

plt.tight_layout()
plt.show()


# Rural vs Urban Monthly Trend During COVID-19

# Create monthly column
data["Month"] = data["Date"].dt.to_period("M").dt.to_timestamp()

# Calculate monthly unemployment rate by area
monthly_area = data.groupby(
    ["Month", "Area"]
)["Estimated Unemployment Rate (%)"].mean().reset_index()

# Plot comparison
plt.figure(figsize=(12, 6))

sns.lineplot(
    data=monthly_area,
    x="Month",
    y="Estimated Unemployment Rate (%)",
    hue="Area",
    marker="o"
)

# Mark COVID analysis period
plt.axvline(
    pd.Timestamp("2020-03-01"),
    color="red",
    linestyle="--",
    label="COVID period"
)

plt.title("Monthly Rural vs Urban Unemployment Trends")
plt.xlabel("Month")
plt.ylabel("Average Unemployment Rate (%)")
plt.xticks(rotation=45)
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()


# Final Analysis and Key Insights

print("\n========== FINAL PROJECT INSIGHTS ==========")

# 1. Overall unemployment rate
overall_rate = data["Estimated Unemployment Rate (%)"].mean()
print("\n1. Overall Average Unemployment Rate:")
print(round(overall_rate, 2), "%")

# 2. Highest unemployment month
monthly_avg = data.groupby(
    data["Date"].dt.to_period("M")
)["Estimated Unemployment Rate (%)"].mean()

highest_month = monthly_avg.idxmax()
lowest_month = monthly_avg.idxmin()

print("\n2. Highest Unemployment Month:")
print(highest_month, "-", round(monthly_avg.max(), 2), "%")

print("\n3. Lowest Unemployment Month:")
print(lowest_month, "-", round(monthly_avg.min(), 2), "%")

# 3. Pre-COVID and COVID comparison
pre_covid = data[data["Date"] < "2020-03-01"]
covid = data[data["Date"] >= "2020-03-01"]

pre_avg = pre_covid["Estimated Unemployment Rate (%)"].mean()
covid_avg = covid["Estimated Unemployment Rate (%)"].mean()

print("\n4. COVID-19 Impact:")
print("Pre-COVID Average:", round(pre_avg, 2), "%")
print("COVID Period Average:", round(covid_avg, 2), "%")
print("Difference:", round(covid_avg - pre_avg, 2), "percentage points")

# 4. Rural vs Urban comparison
area_avg = data.groupby("Area")[
    "Estimated Unemployment Rate (%)"
].mean()

print("\n5. Rural vs Urban Findings:")
print(area_avg.round(2))

# 5. Regional comparison
region_avg = data.groupby("Region")[
    "Estimated Unemployment Rate (%)"
].mean().sort_values(ascending=False)

print("\n6. Highest Unemployment Region:")
print(region_avg.index[0], "-", round(region_avg.iloc[0], 2), "%")

print("\n7. Lowest Unemployment Region:")
print(region_avg.index[-1], "-", round(region_avg.iloc[-1], 2), "%")

print("\n========== ANALYSIS COMPLETED ==========")
