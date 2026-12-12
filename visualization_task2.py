
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load dataset
df = pd.read_csv("datasets/SampleSuperstore.csv")

# Remove duplicate records
df = df.drop_duplicates()

# Create output folder
os.makedirs("outputs", exist_ok=True)

# 1. Sales by Category
category_sales = df.groupby("Category")["Sales"].sum()

plt.figure(figsize=(8, 5))
sns.barplot(x=category_sales.index, y=category_sales.values)

plt.title("Sales by Category")
plt.xlabel("Category")
plt.ylabel("Total Sales")
plt.tight_layout()

plt.savefig("outputs/sales_by_category.png")
plt.show()

# 2. Profit by Region
region_profit = df.groupby("Region")["Profit"].sum()

plt.figure(figsize=(8, 5))
sns.barplot(x=region_profit.index, y=region_profit.values)

plt.title("Profit by Region")
plt.xlabel("Region")
plt.ylabel("Total Profit")
plt.tight_layout()

plt.savefig("outputs/profit_by_region.png")
plt.show()

# 3. Sales by Customer Segment
segment_sales = df.groupby("Segment")["Sales"].sum()

plt.figure(figsize=(7, 7))
plt.pie(
    segment_sales.values,
    labels=segment_sales.index,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Sales by Customer Segment")
plt.tight_layout()

plt.savefig("outputs/sales_by_segment.png")
plt.show()

# 4. Sales vs Profit
plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="Sales",
    y="Profit"
)

plt.title("Sales vs Profit")
plt.xlabel("Sales")
plt.ylabel("Profit")
plt.tight_layout()

plt.savefig("outputs/sales_vs_profit.png")
plt.show()

# 5. Discount vs Profit
plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="Discount",
    y="Profit"
)

plt.title("Discount vs Profit")
plt.xlabel("Discount")
plt.ylabel("Profit")
plt.tight_layout()

plt.savefig("outputs/discount_vs_profit.png")
plt.show()

print("TASK 3: DATA VISUALIZATION COMPLETED!")
