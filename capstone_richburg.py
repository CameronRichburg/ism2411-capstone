"""
ISM2411 Capstone — Small-Business Loan Portfolio Analysis
Author: Cameron Richburg
Date:   12/6/2026

Business Questions:
  1. How does the default rate change as credit scores fall?
  2. Which industries make the bank money, and which lose it?
  3. Do riskier borrowers pay enough extra interest to cover the losses?

AI Disclosure: In the capstone report, I used AI to help me fix the formatting of the document to bring it from 3 pages to 2.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_finance.csv"   # ← your dataset's file
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# ── 2. CLEAN ──────────────────────────────────────────────────
# Document every decision with a comment explaining WHY.
 # 1. Changed the dataset to capstone_finance.csv in order to pull data from the correct set.
 # 2. Replaced order_date with application_date because the finance dataset records application dates
 # 3. added mixed date formatting because of the different formats of application dates.
 # 4. moved the removal of missing dates after date conversion so that invalid dates were also removed.
 # 5. Replaced unit_price with loan_amount to specify to the finance dataset.
 # 6. Converted profit to a float by removing the $ and , to allow for calculations.
 # 7. removed negative loan amounts because negate loans are not valid.
 # 8. Kept negative profits because it shows money lost by the bank on loans.
 # 9. replaced quantity_sold with employees when getting rid of impossible values because employee count measures the business size
 # 10. removed employee counts of 9999 because it is an invalid placeholder.
 # 11. Replaced missing credit scores with the median in order to retain the data without allowing extreme scores to influence the value.
 # 12. Replaced missing regions with Unknown to keep loan information without giving an inaccurate location.
 # 13. Replaced product_category with industry because loans are not categorized as a product.
 # 14. corrected typos resturants and constrction to restaurants and construnction to prevent incorrect groupings.
 # 15. moved duplicate removal to prevent repeated records from affecting statistics.
 # 16. Removed the detail revenue calculation because it is not needed in the finance dataset.
 # 17. Changed the month and quarter calculations to use application_date to allow time based loan analysis.
 # 18. Replaced revenue by region with loan status, industry, and region counts to summarize the loan
 # 19. Added checks to verify that the cleaning was successful.
# Standardize column names
# Standardize column names to maintain consistent formatting
# and make columns easier to reference throughout the code.
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Remove duplicates before calculating statistics to prevent
# the same loan from being counted more than once.
df = df.drop_duplicates()

# Parse application_date using mixed date formats.
# Convert invalid dates to NaT so they can be identified.
df["application_date"] = pd.to_datetime(
    df["application_date"], format="mixed", errors="coerce")


# Drop rows with missing or invalid application dates because
# these loans cannot be accurately included in time-based analysis.
df = df.dropna(subset=["application_date"])

# Remove dollar signs and commas from loan amounts and convert
# them to floats so financial calculations can be performed.
df["loan_amount"] = df["loan_amount"].str.replace("$", "", regex=False)
df["loan_amount"] = df["loan_amount"].str.replace(",", "", regex=False).astype(float)

# Remove dollar signs and commas from profit values and convert
# them to floats so profits and losses can be calculated.
df["profit"] = df["profit"].str.replace("$", "", regex=False)
df["profit"] = df["profit"].str.replace(",", "", regex=False).astype(float)

# Exclude negative loan amounts because a negative amount
# borrowed does not represent a valid loan.
df = df[df["loan_amount"] >= 0]

# Retain negative profit values because they represent
# actual financial losses from defaulted loans.

# Remove impossible employee counts of 9999 because they
# appear to be placeholders that could distort business size statistics.
df = df[df["employees"] != 9999]

# Fill missing credit scores with the median to retain loan
# records while reducing the influence of extreme credit scores.
df["credit_score"] = df["credit_score"].fillna(df["credit_score"].median())

# Replace missing regions with Unknown to retain loan records
# without incorrectly assigning them to a geographic region.
df["region"] = df["region"].fillna("Unknown")

# Standardize industry capitalization and spacing to prevent
# the same industry from appearing as separate categories.
df["industry"] = df["industry"].str.strip().str.title()

# Correct industry misspellings so that loans are grouped
# under their appropriate industry categories.
df["industry"] = df["industry"].replace(
    {"Resturants": "Restaurants", "Constrction": "Construction"})

# ── 3. DERIVED COLUMNS ────────────────────────────────────────

df["month"] = df["application_date"].dt.month
df["quarter"] = df["application_date"].dt.quarter

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nLoan status counts:")
print(df["loan_status"].value_counts())
print("\nIndustry counts:")
print(df["industry"].value_counts())
print("\nRegion counts:")
print(df["region"].value_counts())
print(df.isnull().sum())
print(df.dtypes)
print(df["industry"].value_counts())

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# How does the default rate change as credit scores fall?
# Identify the defaulted loans:
df["defaulted"] = df["loan_status"] == "Default"
# Credit score groups:
df["credit_group"] = pd.cut(
  df["credit_score"],
  bins=[520, 620, 720, 830],
  labels=["520-620","621-720","721-830"],
  include_lowest=True)
# Calculate default rates:
default_rates = df.groupby(
    "credit_group", observed=True)["defaulted"].mean() * 100
print("\nDefault rate by credit score:")
print(default_rates)
# Chart code:
plt.figure(figsize=(8, 5))
default_rates.plot(kind="bar")
plt.title("Default Rate by Credit Score")
plt.xlabel("Credit Score Range")
plt.ylabel("Default Rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("charts/question1.png", dpi=150, bbox_inches="tight")
plt.show()
# One thing I found interesting was that the 520-620 credit score range has a much higher default rate compared to the 721-830 group, almost 6 times as much.
#  ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Which industries make the bank money, and which lose it?
# Analysis code: 
# Group loans by industry and calculate profit:
industry_profit = df.groupby("industry")["profit"].sum()
#Sort industries from highest to lowest profit.
industry_profit = industry_profit.sort_values(ascending=False)
# display total profit by industry:
print("\nTotal profit by industry")
print(industry_profit)
# Chart code:
plt.figure(figsize=(10,5))
industry_profit.plot(kind="bar")
plt.axhline(0, color="black", linewidth=1)
plt.title("Total Bank Profit by Industry")
plt.xlabel("Industry")
plt.ylabel("Total Profit ($)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("charts/question2.png", dpi=150, bbox_inches="tight")
plt.show()
# I found that the restaurant industry is by far the least profitable industry for banks, with a total loss of $4.56 million.
# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Do riskier borrowers pay enough extra interest to cover the losses.
# Analysis code:
# Group borrowers by credit score and calculate:
risk_summary=df.groupby("credit_group", observed=True).agg(
    average_interest_rate=("interest_rate", "mean"),
    average_profit=("profit", "mean"),
    total_profit=("profit", "sum"),
    loan_count=("loan_id", "count"))
# Display financial results for each group:
print("\nInterest rates and profitability by credit score:")
print(risk_summary.round(2))
# chart code:
plt.figure(figsize=(8, 5))
risk_summary["average_profit"].plot(kind="bar")
plt.axhline(0, color="black", linewidth=1)
plt.title("Average Loan Profit by Credit Score")
plt.xlabel("Credit Score Range")
plt.ylabel("Average Profit per loan ($)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("charts/question3.png", dpi=150, bbox_inches="tight")
plt.show()
# I found that the 520-620 low credit score group had an average annual interest rate of 13.73%, while the 721-830 group had a rate of 7.69%.


# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")