import pandas as pd
from scipy.stats import pearsonr

# Load dataset
df = pd.read_csv("datasets/SampleSuperstore.csv")

# Basic dataset information
print("First Five Records")
print(df.head())

print("\nDataset Information")
df.info()

print("\nDataset Shape")
print(df.shape)

print("\nColumn Names")
print(df.columns.tolist())


# STEP 1: DATA CLEANING
print("\nDATA CLEANING")

print("\nMissing Values")
print(df.isnull().sum())

print("\nDuplicate Records")
print(df.duplicated().sum())

df = df.drop_duplicates()

print("\nData Types")
print(df.dtypes)

print("\nStatistical Summary")
print(df.describe())

print("\nDataset Shape After Cleaning")
print(df.shape)


# STEP 2: BUSINESS DATA ANALYSIS
print("\nBUSINESS DATA ANALYSIS")

category_sales = df.groupby("Category")["Sales"].sum()
print("\nSales by Category")
print(category_sales.sort_values(ascending=False))

region_profit = df.groupby("Region")["Profit"].sum()
print("\nProfit by Region")
print(region_profit.sort_values(ascending=False))

segment_sales = df.groupby("Segment")["Sales"].sum()
print("\nSales by Customer Segment")
print(segment_sales.sort_values(ascending=False))

sub_profit = df.groupby("Sub-Category")["Profit"].sum()
print("\nProfit by Sub-Category")
print(sub_profit.sort_values())

discount_profit = df.groupby("Discount")["Profit"].mean()
print("\nAverage Profit by Discount")
print(discount_profit)


# STEP 3: TRENDS, PATTERNS AND OUTLIERS
print("\nTRENDS AND PATTERNS")

print("\nHighest Sales Category")
print(category_sales.idxmax())

print("\nHighest Profit Region")
print(region_profit.idxmax())

print("\nMost Profitable Sub-Category")
print(sub_profit.idxmax())

print("\nLowest Profit Sub-Category")
print(sub_profit.idxmin())

# Sales outlier detection
Q1 = df["Sales"].quantile(0.25)
Q3 = df["Sales"].quantile(0.75)
IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

sales_outliers = df[
    (df["Sales"] < lower_limit) |
    (df["Sales"] > upper_limit)
]

print("\nSales Outliers")
print(len(sales_outliers))

# Profit outlier detection
Q1_profit = df["Profit"].quantile(0.25)
Q3_profit = df["Profit"].quantile(0.75)
IQR_profit = Q3_profit - Q1_profit

lower_profit = Q1_profit - 1.5 * IQR_profit
upper_profit = Q3_profit + 1.5 * IQR_profit

profit_outliers = df[
    (df["Profit"] < lower_profit) |
    (df["Profit"] > upper_profit)
]

print("\nProfit Outliers")
print(len(profit_outliers))


# STEP 4: HYPOTHESIS TESTING
print("\nHYPOTHESIS TESTING")

correlation, p_value = pearsonr(
    df["Discount"],
    df["Profit"]
)

print("\nCorrelation:", correlation)
print("P-value:", p_value)

if p_value < 0.05:
    print("There is a statistically significant relationship.")
else:
    print("There is no statistically significant relationship.")

if correlation < 0:
    print("Discount and Profit have a negative relationship.")
else:
    print("Discount and Profit have a positive relationship.")


# STEP 5: DATA ISSUES IDENTIFICATION
print("\nDATA ISSUES")

negative_profit = df[df["Profit"] < 0]
print("\nNegative Profit Records")
print(len(negative_profit))

high_discount = df[df["Discount"] >= 0.50]
print("\nHigh Discount Records")
print(len(high_discount))

print("\nSales Outliers")
print(len(sales_outliers))

print("\nProfit Outliers")
print(len(profit_outliers))

print("\nEDA COMPLETED")
