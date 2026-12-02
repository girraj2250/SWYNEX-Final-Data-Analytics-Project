# %%
# Import Required Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Display settings
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', 100)

print("Libraries Imported Successfully!")

# %%
df = pd.read_csv("EV data by country 2026.csv")

# %%
# Dataset Overview

print("Dataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
display(df.describe(include="all").T)

# %%
# Missing Value Analysis

missing_data = pd.DataFrame({
    "Missing Values": df.isnull().sum(),
    "Missing Percentage": (
        df.isnull().sum() / len(df) * 100
    ).round(2)
})

display(missing_data.sort_values(
    by="Missing Percentage",
    ascending=False
))

# %%
# Create a clean copy of original dataset

df_clean = df.copy()

# Handle missing values

df_clean["unit"] = df_clean["unit"].fillna("Not Specified")

df_clean["region_country"] = df_clean["region_country"].fillna("Unknown")

print("Missing Values Handled Successfully!")

# %%
# Missing Values After Cleaning

print("Missing Values After Cleaning:")

display(pd.DataFrame({
    "Missing Values": df_clean.isnull().sum(),
    "Missing Percentage": (
        df_clean.isnull().sum() / len(df_clean) * 100
    ).round(2)
}))

# %%
# Duplicate Records Analysis

print("Total Duplicate Rows:", df_clean.duplicated().sum())

duplicate_records = df_clean[df_clean.duplicated(keep=False)]

display(duplicate_records.head(10))

# %%
# Remove Exact Duplicate Rows

before_cleaning = len(df_clean)

df_clean = df_clean.drop_duplicates()

after_cleaning = len(df_clean)

print("Before Removing Duplicates:", before_cleaning)
print("After Removing Duplicates:", after_cleaning)
print("Duplicates Removed:", before_cleaning - after_cleaning)
print("Remaining Duplicates:", df_clean.duplicated().sum())

# %%
# Text Standardization

text_columns = df_clean.select_dtypes(include="object").columns

for col in text_columns:
    df_clean[col] = df_clean[col].str.strip()

print("Text Standardization Completed!")

print("\nCleaned Text Columns:")
print(text_columns.tolist())

# %%
# Data Type Conversion

print("Before Conversion:")
print(df_clean.dtypes)

df_clean["year"] = pd.to_numeric(
    df_clean["year"], errors="coerce"
)

df_clean["value"] = pd.to_numeric(
    df_clean["value"], errors="coerce"
)

print("\nAfter Conversion:")
print(df_clean.dtypes)

print("\nData Type Conversion Completed!")

# %%
# Data Validation

print("INVALID YEAR RECORDS:")
print(((df_clean["year"] < 2010) |
       (df_clean["year"] > 2035)).sum())

print("\nNEGATIVE VALUES:")
print((df_clean["value"] < 0).sum())

print("\nZERO VALUES:")
print((df_clean["value"] == 0).sum())

print("\nMISSING VALUES:")
print(df_clean.isnull().sum())


# %%
# Category Distribution

print("EV Categories:")
display(df_clean["category"].value_counts())

print("\nPowertrain Distribution:")
display(df_clean["powertrain"].value_counts())

print("\nMode Distribution:")
display(df_clean["mode"].value_counts())

print("\nTop 15 Countries:")
display(df_clean["region_country"].value_counts().head(15))

# %%
print("=" * 45)
print("FINAL DATA CLEANING REPORT")
print("=" * 45)

print("Total Records:", len(df_clean))
print("Total Columns:", len(df_clean.columns))
print("Duplicate Rows:", df_clean.duplicated().sum())
print("Missing Values:", df_clean.isnull().sum().sum())
print("Unique Countries:", df_clean["region_country"].nunique())
print("Year Range:", df_clean["year"].min(), "-", df_clean["year"].max())

print("=" * 45)

# %%
# EDA Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["figure.figsize"] = (12, 6)
plt.rcParams["figure.dpi"] = 120

print("EDA Environment Ready!")

# %%
# Global Historical EV Stock

world_ev_stock = df_clean[
    (df_clean["region_country"] == "World") &
    (df_clean["category"] == "Historical") &
    (df_clean["parameter"] == "EV stock") &
    (df_clean["mode"] == "Cars") &
    (df_clean["powertrain"] == "EV")
].copy()

world_ev_stock = world_ev_stock.sort_values("year")

display(world_ev_stock[
    ["year", "value", "unit"]
])

# %%
# Global EV Growth Visualization

plt.figure(figsize=(13, 6))

plt.plot(
    world_ev_stock["year"],
    world_ev_stock["value"] / 1_000_000,
    marker="o",
    linewidth=2.5
)

plt.title("Global Electric Car Stock Growth (Historical)",
          fontsize=16)

plt.xlabel("Year")
plt.ylabel("EV Stock (Millions)")

plt.grid(alpha=0.3)
plt.xticks(world_ev_stock["year"], rotation=45)

plt.tight_layout()
plt.show()

# %%
# Global EV Growth KPI

first_year = world_ev_stock.iloc[0]
latest_year = world_ev_stock.iloc[-1]

growth = (
    (latest_year["value"] - first_year["value"])
    / first_year["value"]
) * 100

print("GLOBAL EV STOCK ANALYSIS")
print("-" * 35)

print("Starting Year:", first_year["year"])
print("Latest Year:", latest_year["year"])

print("Starting EV Stock:",
      f"{first_year['value']:,.0f}")

print("Latest EV Stock:",
      f"{latest_year['value']:,.0f}")

print("Overall Growth:",
      f"{growth:,.2f}%")

# %%
# Top 10 Countries by EV Stock

country_ev = df_clean[
    (df_clean["category"] == "Historical") &
    (df_clean["parameter"] == "EV stock") &
    (df_clean["mode"] == "Cars") &
    (df_clean["powertrain"] == "BEV") &
    (df_clean["Aggregate group"] == "Other")
].copy()

latest_year = country_ev["year"].max()

top_countries = (
    country_ev[country_ev["year"] == latest_year]
    .groupby("region_country", as_index=False)["value"]
    .sum()
    .sort_values("value", ascending=False)
    .head(10)
)

print("Latest Historical Year:", latest_year)

display(top_countries)

# %%
plt.figure(figsize=(13, 7))

plt.barh(
    top_countries["region_country"],
    top_countries["value"]
)

plt.title(
    f"Top 10 Countries by BEV Stock ({latest_year})",
    fontsize=16
)

plt.xlabel("Number of Electric Vehicles")
plt.ylabel("Country")

plt.gca().invert_yaxis()
plt.grid(axis="x", alpha=0.3)

plt.tight_layout()
plt.show()

# %%
# Country-wise BEV Stock Share

total_stock = top_countries["value"].sum()

top_countries["Market Share (%)"] = (
    top_countries["value"] / total_stock * 100
).round(2)

display(
    top_countries.sort_values(
        "Market Share (%)",
        ascending=False
    )
)

# %%
# BEV vs PHEV Analysis

powertrain_comparison = df_clean[
    (df_clean["category"] == "Historical") &
    (df_clean["parameter"] == "EV stock") &
    (df_clean["mode"] == "Cars") &
    (df_clean["powertrain"].isin(["BEV", "PHEV"])) &
    (df_clean["Aggregate group"] == "Other")
]

comparison = (
    powertrain_comparison[
        powertrain_comparison["year"] == latest_year
    ]
    .groupby("powertrain")["value"]
    .sum()
)

display(comparison)

comparison.plot(
    kind="bar",
    figsize=(9, 5),
    title=f"BEV vs PHEV Stock ({latest_year})"
)

plt.ylabel("Vehicle Stock")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# %%
# Business Insights

print("COUNTRY-WISE EV MARKET INSIGHTS")
print("=" * 40)

print("Latest Year:", latest_year)

print("\nTop Performing Country:")
print(top_countries.iloc[0]["region_country"])

print("\nHighest BEV Stock:")
print(f"{top_countries.iloc[0]['value']:,.0f}")

print("\nTop 10 Combined Market Share:")
print(f"{top_countries['Market Share (%)'].sum():.2f}%")

# %%
# Global Historical EV Sales

global_sales = df_clean[
    (df_clean["parameter"] == "EV sales") &
    (df_clean["category"] == "Historical") &
    (df_clean["mode"] == "Cars") &
    (df_clean["powertrain"] == "EV") &
    (df_clean["Aggregate group"] == "_World")
].copy()

global_sales = global_sales.sort_values("year")

display(global_sales[["year", "value", "unit"]])

# %%
plt.figure(figsize=(13, 6))

plt.plot(
    global_sales["year"],
    global_sales["value"] / 1_000_000,
    marker="o",
    linewidth=2.5
)

plt.title("Global Electric Car Sales Trend", fontsize=16)
plt.xlabel("Year")
plt.ylabel("EV Sales (Millions)")
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()

# %%
# Year-over-Year Growth

global_sales = global_sales.sort_values("year").copy()

global_sales["Previous Year Sales"] = (
    global_sales["value"].shift(1)
)

global_sales["YoY Growth (%)"] = (
    global_sales["value"].pct_change() * 100
).round(2)

display(
    global_sales[
        ["year", "value", "Previous Year Sales", "YoY Growth (%)"]
    ]
)

# %%
# BEV vs PHEV Global Sales

bev_phev = df_clean[
    (df_clean["parameter"] == "EV sales") &
    (df_clean["category"] == "Historical") &
    (df_clean["mode"] == "Cars") &
    (df_clean["powertrain"].isin(["BEV", "PHEV"])) &
    (df_clean["Aggregate group"] == "_World")
].copy()

latest_sales_year = bev_phev["year"].max()

latest_comparison = (
    bev_phev[bev_phev["year"] == latest_sales_year]
    .groupby("powertrain")["value"]
    .sum()
)

display(latest_comparison)

latest_comparison.plot(
    kind="bar",
    figsize=(9, 5),
    title=f"Global BEV vs PHEV Sales ({latest_sales_year})"
)

plt.xlabel("Powertrain")
plt.ylabel("Vehicles Sold")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# %%
# Top 10 EV Sales Countries

country_sales = df_clean[
    (df_clean["parameter"] == "EV sales") &
    (df_clean["category"] == "Historical") &
    (df_clean["mode"] == "Cars") &
    (df_clean["powertrain"] == "EV") &
    (df_clean["Aggregate group"] == "Other")
].copy()

latest_country_year = country_sales["year"].max()

top_sales_countries = (
    country_sales[country_sales["year"] == latest_country_year]
    .groupby("region_country", as_index=False)["value"]
    .sum()
    .sort_values("value", ascending=False)
    .head(10)
)

display(top_sales_countries)

# %%
plt.figure(figsize=(13, 7))

plt.barh(
    top_sales_countries["region_country"],
    top_sales_countries["value"]
)

plt.title(
    f"Top 10 Countries by EV Sales ({latest_country_year})",
    fontsize=16
)

plt.xlabel("EV Sales (Vehicles)")
plt.ylabel("Country")

plt.gca().invert_yaxis()
plt.grid(axis="x", alpha=0.3)

plt.tight_layout()
plt.show()

# %%
print("=" * 45)
print("GLOBAL EV SALES BUSINESS INSIGHTS")
print("=" * 45)

print("Latest Global Sales Year:", global_sales["year"].max())

print(
    "Latest Global EV Sales:",
    f"{global_sales.iloc[-1]['value']:,.0f}"
)

print(
    "Highest Sales Country:",
    top_sales_countries.iloc[0]["region_country"]
)

print(
    "Highest Country Sales:",
    f"{top_sales_countries.iloc[0]['value']:,.0f}"
)

print("=" * 45)

# %%
# EV Charging Infrastructure Analysis

charging_df = df_clean[
    (df_clean["parameter"] == "EV charging points") &
    (df_clean["category"] == "Historical") &
    (df_clean["mode"] == "EVSE") &
    (df_clean["Aggregate group"] == "Other")
].copy()

print("Charging Infrastructure Records:", len(charging_df))

display(charging_df.head(10))

# %%
# Global Charging Infrastructure Trend

world_charging = df_clean[
    (df_clean["parameter"] == "EV charging points") &
    (df_clean["category"] == "Historical") &
    (df_clean["mode"] == "EVSE") &
    (df_clean["Aggregate group"] == "_World")
].copy()

world_trend = (
    world_charging.groupby("year")["value"]
    .sum()
    .reset_index()
)

plt.figure(figsize=(13, 6))

plt.plot(
    world_trend["year"],
    world_trend["value"],
    marker="o",
    linewidth=2.5
)

plt.title("Global EV Charging Points Growth", fontsize=16)
plt.xlabel("Year")
plt.ylabel("Charging Points")
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()

# %%
# Latest Available Historical Year

charging_year = charging_df["year"].max()

country_charging = (
    charging_df[charging_df["year"] == charging_year]
    .groupby("region_country")["value"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

print("Latest Year:", charging_year)

display(country_charging)

# %%
plt.figure(figsize=(13, 7))

country_charging.sort_values().plot(
    kind="barh"
)

plt.title(
    f"Top 10 Countries by EV Charging Points ({charging_year})",
    fontsize=16
)

plt.xlabel("Number of Charging Points")
plt.ylabel("Country")
plt.grid(axis="x", alpha=0.3)

plt.tight_layout()
plt.show()

# %%
# Charging Type Analysis

charging_types = (
    charging_df[
        charging_df["year"] == charging_year
    ]
    .groupby("powertrain")["value"]
    .sum()
    .sort_values(ascending=False)
)

display(charging_types)

plt.figure(figsize=(10, 6))

charging_types.plot(
    kind="bar"
)

plt.title(
    f"Charging Infrastructure by Type ({charging_year})"
)

plt.xlabel("Charging Type")
plt.ylabel("Charging Points")
plt.xticks(rotation=20)
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.show()

# %%
# Infrastructure KPIs

total_charging = charging_types.sum()

fast_charging = charging_types[
    charging_types.index.isin([
        "Publicly available fast",
        "Publicly available ultra-fast"
    ])
].sum()

print("=" * 45)
print("EV CHARGING INFRASTRUCTURE KPIs")
print("=" * 45)

print("Latest Year:", charging_year)

print("Total Charging Points:",
      f"{total_charging:,.0f}")

print("Fast + Ultra-Fast Charging:",
      f"{fast_charging:,.0f}")

print("Fast Charging Share:",
      f"{(fast_charging / total_charging * 100):.2f}%")

print("=" * 45)

# %%
# Filter Future Projection Records

projection_df = df_clean[
    df_clean["category"].isin([
        "Projection-STEPS",
        "Projection-CPS"
    ])
].copy()

print("Total Projection Records:", len(projection_df))

print("\nProjection Scenarios:")
print(projection_df["category"].value_counts())

print("\nProjection Years:")
print(sorted(projection_df["year"].unique()))

display(projection_df.head())

# %%
# Global EV Stock Comparison

stock_projection = projection_df[
    (projection_df["parameter"] == "EV stock") &
    (projection_df["mode"] == "Cars") &
    (projection_df["powertrain"] == "EV") &
    (projection_df["Aggregate group"] == "_World")
]

stock_comparison = stock_projection[
    ["category", "year", "value"]
].copy()

stock_comparison["value_millions"] = (
    stock_comparison["value"] / 1_000_000
)

display(stock_comparison)

# %%
# STEPS vs CPS Visualization

plt.figure(figsize=(10, 6))

plt.bar(
    stock_comparison["category"],
    stock_comparison["value_millions"]
)

plt.title("Global Electric Car Stock Projection - 2035")
plt.xlabel("Projection Scenario")
plt.ylabel("EV Stock (Millions)")

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

# %%
# Global EV Sales Projection

sales_projection = projection_df[
    (projection_df["parameter"] == "EV sales") &
    (projection_df["mode"] == "Cars") &
    (projection_df["powertrain"] == "EV") &
    (projection_df["Aggregate group"] == "_World")
]

sales_comparison = sales_projection[
    ["category", "year", "value"]
].copy()

sales_comparison["Sales_Millions"] = (
    sales_comparison["value"] / 1_000_000
)

display(sales_comparison)

sales_comparison.plot(
    x="category",
    y="Sales_Millions",
    kind="bar",
    legend=False,
    figsize=(9, 5),
    title="Global EV Sales Projection - 2035"
)

plt.ylabel("EV Sales (Millions)")
plt.xlabel("Scenario")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# %%
# EV Sales Share by Vehicle Type

share_projection = projection_df[
    (projection_df["parameter"] == "EV sales share") &
    (projection_df["powertrain"] == "EV") &
    (projection_df["Aggregate group"] == "_World")
]

share_comparison = share_projection.pivot(
    index="mode",
    columns="category",
    values="value"
)

display(share_comparison)

share_comparison.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("2035 EV Sales Share by Vehicle Type")
plt.xlabel("Vehicle Type")
plt.ylabel("EV Sales Share (%)")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()

# %%
# Business Insights

steps_stock = stock_projection.loc[
    stock_projection["category"] == "Projection-STEPS",
    "value"
].sum()

cps_stock = stock_projection.loc[
    stock_projection["category"] == "Projection-CPS",
    "value"
].sum()

difference = steps_stock - cps_stock

print("=" * 50)
print("2035 GLOBAL EV PROJECTION INSIGHTS")
print("=" * 50)

print("STEPS EV Stock:", f"{steps_stock:,.0f}")
print("CPS EV Stock:", f"{cps_stock:,.0f}")

print("Difference:", f"{difference:,.0f}")

print(
    "STEPS vs CPS Difference (%):",
    f"{(difference / cps_stock) * 100:.2f}%"
)

print("=" * 50)

# %%
# EV Price Analysis

price_df = df_clean[
    (df_clean["parameter"] == "price_mean_2025USD") &
    (df_clean["mode"] == "All cars") &
    (df_clean["powertrain"].isin(["BEV", "ICEV", "PHEV"]))
].copy()

price_year = price_df["year"].max()

price_analysis = (
    price_df[price_df["year"] == price_year]
    .groupby("powertrain")["value"]
    .mean()
)

print("Price Data Year:", price_year)
display(price_analysis)

# %%
price_analysis.plot(
    kind="bar",
    figsize=(10, 6),
    title=f"Average Vehicle Price Comparison ({price_year})"
)

plt.xlabel("Vehicle Powertrain")
plt.ylabel("Average Price (2025 USD)")
plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

# %%
# EVs per Public Charging Point

infrastructure = df_clean[
    (df_clean["parameter"] == "Electric LDVs per charging point") &
    (df_clean["category"] == "Historical") &
    (df_clean["Aggregate group"] == "Other")
].copy()

latest_infra_year = infrastructure["year"].max()

top_infrastructure = (
    infrastructure[
        infrastructure["year"] == latest_infra_year
    ][["region_country", "value"]]
    .sort_values("value", ascending=False)
    .head(15)
)

display(top_infrastructure)

# %%
plt.figure(figsize=(13, 7))

plt.barh(
    top_infrastructure["region_country"],
    top_infrastructure["value"]
)

plt.title(
    f"EVs per Public Charging Point ({latest_infra_year})"
)

plt.xlabel("Electric LDVs per Charging Point")
plt.ylabel("Country")

plt.gca().invert_yaxis()
plt.grid(axis="x", alpha=0.3)

plt.tight_layout()
plt.show()

# %%
# Global Oil Displacement

oil_data = df_clean[
    (df_clean["parameter"] == "Oil displacement Mlge") &
    (df_clean["category"] == "Historical") &
    (df_clean["Aggregate group"] == "_World")
].copy()

oil_trend = (
    oil_data.groupby("year")["value"]
    .sum()
    .reset_index()
)

display(oil_trend)

plt.figure(figsize=(12, 6))

plt.plot(
    oil_trend["year"],
    oil_trend["value"],
    marker="o",
    linewidth=2
)

plt.title("Global Oil Displacement Through EV Adoption")
plt.xlabel("Year")
plt.ylabel("Oil Displacement (Million Litres Gasoline Equivalent)")
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()

# %%
# Global EV Electricity Demand

electricity_data = df_clean[
    (df_clean["parameter"] == "Electricity demand") &
    (df_clean["category"] == "Historical") &
    (df_clean["Aggregate group"] == "_World")
].copy()

electricity_trend = (
    electricity_data.groupby("year")["value"]
    .sum()
    .reset_index()
)

display(electricity_trend)

plt.figure(figsize=(12, 6))

plt.plot(
    electricity_trend["year"],
    electricity_trend["value"],
    marker="o",
    linewidth=2
)

plt.title("Global EV Electricity Demand Trend")
plt.xlabel("Year")
plt.ylabel("Electricity Demand (GWh)")
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()

# %%
print("=" * 55)
print("GLOBAL EV BUSINESS ANALYSIS")
print("=" * 55)

print("Latest Price Year:", price_year)
print("Latest Infrastructure Year:", latest_infra_year)

print("\nAverage Vehicle Prices:")
display(price_analysis)

print("\nHighest EVs per Charging Point:")
display(top_infrastructure.head(5))

print("\nLatest Global Oil Displacement:")
print(oil_trend.tail(1))

print("\nLatest Global Electricity Demand:")
print(electricity_trend.tail(1))

print("=" * 55)

# %%
import matplotlib.pyplot as plt
import seaborn as sns

# Professional Multi-Color Theme

sns.set_theme(style="whitegrid", context="notebook")

colors = [
    "#7C3AED", "#F97316", "#10B981",
    "#EF4444", "#EAB308", "#EC4899",
    "#6366F1", "#14B8A6", "#F43F5E",
    "#A855F7"
]

print("Multi-Color Visualization Theme Activated!")

# %%
print(df.columns.tolist())

# %%
powertrain_data = df["powertrain"].value_counts()

# %%
# Select only BEV and PHEV categories

powertrain_data = df["powertrain"].astype(str).str.strip().str.upper().value_counts()

powertrain_data = powertrain_data[
    powertrain_data.index.isin(["BEV", "PHEV"])
]

print(powertrain_data)

# %%
import matplotlib.pyplot as plt

plt.figure(figsize=(9, 7))

colors = ["#7C3AED", "#F97316"]

plt.pie(
    powertrain_data,
    labels=powertrain_data.index,
    autopct="%1.1f%%",
    startangle=90,
    colors=colors,
    pctdistance=0.75,
    labeldistance=1.12,
    wedgeprops={
        "width": 0.40,
        "edgecolor": "white",
        "linewidth": 3
    },
    textprops={
        "fontsize": 13,
        "fontweight": "bold"
    }
)

plt.title(
    "BEV vs PHEV Distribution",
    fontsize=17,
    fontweight="bold",
    pad=25
)

plt.tight_layout()
plt.show()

# %%
# Check available categories and parameters

print("Categories:")
print(df["category"].unique())

print("\nParameters:")
print(df["parameter"].unique())

print("\nYears:")
print(sorted(df["year"].dropna().unique()))

# %%
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Select the most common parameter
selected_parameter = df["parameter"].value_counts().index[0]

# Filter data for selected parameter
trend_data = df[
    df["parameter"] == selected_parameter
].copy()

# Remove missing values
trend_data = trend_data.dropna(
    subset=["year", "value", "powertrain"]
)

# Keep one unit to avoid mixing different measurements
selected_unit = trend_data["unit"].mode()[0]

trend_data = trend_data[
    trend_data["unit"] == selected_unit
]

# Aggregate yearly data by powertrain
yearly_trend = trend_data.groupby(
    ["year", "powertrain"]
)["value"].mean().reset_index()

# Create visualization
plt.figure(figsize=(13, 7))

sns.lineplot(
    data=yearly_trend,
    x="year",
    y="value",
    hue="powertrain",
    marker="o",
    linewidth=2.5,
    palette="bright"
)

plt.title(
    f"Year-wise EV Market Trend - {selected_parameter}",
    fontsize=16,
    fontweight="bold",
    pad=20
)

plt.xlabel("Year", fontsize=12)
plt.ylabel(f"Value ({selected_unit})", fontsize=12)

plt.xticks(sorted(yearly_trend["year"].unique()), rotation=45)

plt.grid(
    True,
    linestyle="--",
    alpha=0.4
)

plt.legend(
    title="Powertrain",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

plt.tight_layout()
plt.show()

# %%
import matplotlib.pyplot as plt
import pandas as pd

# Create a copy of dataset
country_data = df.copy()

# Select most common parameter
selected_parameter = country_data["parameter"].value_counts().index[0]

# Filter selected parameter
country_data = country_data[
    country_data["parameter"] == selected_parameter
].copy()

# Select latest available year
latest_year = country_data["year"].max()

country_data = country_data[
    country_data["year"] == latest_year
]

# Select most common unit
selected_unit = country_data["unit"].mode()[0]

country_data = country_data[
    country_data["unit"] == selected_unit
]

# Calculate country-wise average
top_countries = (
    country_data.groupby("region_country")["value"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
)

# Create visualization
plt.figure(figsize=(12, 7))

colors = [
    "#7C3AED", "#9333EA", "#A855F7",
    "#C084FC", "#F97316", "#FB923C",
    "#FDBA74", "#0EA5E9", "#38BDF8",
    "#14B8A6"
]

bars = plt.bar(
    top_countries.index,
    top_countries.values,
    color=colors
)

# Add value labels
for bar in bars:
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{bar.get_height():,.1f}",
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold"
    )

plt.title(
    f"Top 10 EV Countries ({latest_year})",
    fontsize=17,
    fontweight="bold",
    pad=20
)

plt.xlabel("Country", fontsize=12)
plt.ylabel(f"Value ({selected_unit})", fontsize=12)

plt.xticks(rotation=35, ha="right")

plt.grid(axis="y", linestyle="--", alpha=0.3)

plt.tight_layout()
plt.show()

# %%
import matplotlib.pyplot as plt
import pandas as pd

# Create dataset copy
growth_data = df.copy()

# Select most common parameter
selected_parameter = growth_data["parameter"].value_counts().index[0]

growth_data = growth_data[
    growth_data["parameter"] == selected_parameter
].copy()

# Select most common unit
selected_unit = growth_data["unit"].mode()[0]

growth_data = growth_data[
    growth_data["unit"] == selected_unit
]

# Calculate yearly average
yearly_data = (
    growth_data.groupby("year")["value"]
    .mean()
    .sort_index()
)

# Calculate year-over-year growth
growth_percentage = yearly_data.pct_change() * 100

# Create visualization
plt.figure(figsize=(12, 7))

colors = [
    "#7C3AED" if x >= 0 else "#F97316"
    for x in growth_percentage.fillna(0)
]

bars = plt.bar(
    growth_percentage.index.astype(str),
    growth_percentage.values,
    color=colors,
    width=0.65
)

# Add percentage labels
for bar in bars:
    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.1f}%",
        ha="center",
        va="bottom" if height >= 0 else "top",
        fontsize=10,
        fontweight="bold"
    )

plt.axhline(0, color="black", linewidth=1)

plt.title(
    "Year-wise EV Market Growth (%)",
    fontsize=17,
    fontweight="bold",
    pad=20
)

plt.xlabel("Year", fontsize=12)
plt.ylabel("Growth (%)", fontsize=12)

plt.grid(axis="y", linestyle="--", alpha=0.3)

plt.tight_layout()
plt.show()

# %%
import matplotlib.pyplot as plt
import pandas as pd

# Create dataset copy
comparison_data = df.copy()

# Select most common parameter
selected_parameter = comparison_data["parameter"].value_counts().index[0]

comparison_data = comparison_data[
    comparison_data["parameter"] == selected_parameter
].copy()

# Select latest year
latest_year = comparison_data["year"].max()

comparison_data = comparison_data[
    comparison_data["year"] == latest_year
]

# Select most common unit
selected_unit = comparison_data["unit"].mode()[0]

comparison_data = comparison_data[
    comparison_data["unit"] == selected_unit
]

# Calculate powertrain-wise average
powertrain_comparison = (
    comparison_data.groupby("powertrain")["value"]
    .mean()
    .sort_values(ascending=False)
)

# Visualization
plt.figure(figsize=(11, 7))

colors = [
    "#7C3AED", "#F97316", "#0EA5E9",
    "#14B8A6", "#EAB308", "#EC4899"
]

bars = plt.bar(
    powertrain_comparison.index,
    powertrain_comparison.values,
    color=colors[:len(powertrain_comparison)]
)

# Add value labels
for bar in bars:
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{bar.get_height():,.1f}",
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold"
    )

plt.title(
    f"Powertrain-wise EV Market Comparison ({latest_year})",
    fontsize=16,
    fontweight="bold",
    pad=20
)

plt.xlabel("Powertrain", fontsize=12)
plt.ylabel(f"Value ({selected_unit})", fontsize=12)

plt.grid(axis="y", linestyle="--", alpha=0.3)

plt.tight_layout()
plt.show()

# %%
import matplotlib.pyplot as plt

# Prepare category data
category_data = df.copy()

selected_parameter = category_data["parameter"].value_counts().index[0]

category_data = category_data[
    category_data["parameter"] == selected_parameter
].copy()

# Latest year
latest_year = category_data["year"].max()

category_data = category_data[
    category_data["year"] == latest_year
]

# Select common unit
selected_unit = category_data["unit"].mode()[0]

category_data = category_data[
    category_data["unit"] == selected_unit
]

# Category-wise average
category_summary = (
    category_data.groupby("category")["value"]
    .mean()
    .sort_values(ascending=False)
)

# Plot
plt.figure(figsize=(11, 7))

colors = [
    "#7C3AED", "#F97316", "#0EA5E9",
    "#14B8A6", "#EAB308", "#EC4899"
]

bars = plt.bar(
    category_summary.index.astype(str),
    category_summary.values,
    color=colors[:len(category_summary)]
)

for bar in bars:
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{bar.get_height():,.1f}",
        ha="center",
        va="bottom",
        fontsize=10
    )

plt.title(
    f"EV Category-wise Market Analysis ({latest_year})",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel("Category")
plt.ylabel(f"Value ({selected_unit})")
plt.xticks(rotation=30, ha="right")
plt.grid(axis="y", linestyle="--", alpha=0.3)

plt.tight_layout()
plt.show()

# %%
import matplotlib.pyplot as plt

# Prepare regional data
region_data = df.copy()

selected_parameter = region_data["parameter"].value_counts().index[0]

region_data = region_data[
    region_data["parameter"] == selected_parameter
].copy()

# Select latest year
latest_year = region_data["year"].max()

region_data = region_data[
    region_data["year"] == latest_year
]

# Select common unit
selected_unit = region_data["unit"].mode()[0]

region_data = region_data[
    region_data["unit"] == selected_unit
]

# Calculate region-wise average
region_summary = (
    region_data.groupby("region_country")["value"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
)

# Create horizontal bar chart
plt.figure(figsize=(12, 7))

colors = [
    "#7C3AED", "#9333EA", "#A855F7",
    "#C084FC", "#F97316", "#FB923C",
    "#FDBA74", "#0EA5E9", "#38BDF8",
    "#14B8A6"
]

bars = plt.barh(
    region_summary.index,
    region_summary.values,
    color=colors[:len(region_summary)]
)

plt.gca().invert_yaxis()

for bar in bars:
    plt.text(
        bar.get_width(),
        bar.get_y() + bar.get_height() / 2,
        f" {bar.get_width():,.1f}",
        va="center",
        fontsize=10
    )

plt.title(
    f"Top 10 EV Regions/Countries ({latest_year})",
    fontsize=16,
    fontweight="bold",
    pad=15
)

plt.xlabel(f"Value ({selected_unit})")
plt.ylabel("Region / Country")
plt.grid(axis="x", linestyle="--", alpha=0.3)

plt.tight_layout()
plt.show()

# %%
import matplotlib.pyplot as plt
import pandas as pd

# Create dataset copy
sales_data = df.copy()

# Find EV sales parameter
sales_parameters = sales_data[
    sales_data["parameter"].str.contains(
        "EV sales", case=False, na=False
    )
]["parameter"].unique()

print("Available EV Sales Parameters:", sales_parameters)

# %%
# Filter EV sales data
selected_parameter = "EV sales"

sales_data = sales_data[
    sales_data["parameter"] == selected_parameter
].copy()

# Check available aggregate groups
print(sales_data["Aggregate group"].value_counts())

# %%
# Select global data to avoid double counting countries
if "World" in sales_data["region_country"].values:
    sales_data = sales_data[
        sales_data["region_country"] == "World"
    ]

# Keep one unit
selected_unit = sales_data["unit"].mode()[0]

sales_data = sales_data[
    sales_data["unit"] == selected_unit
]

# Year-wise powertrain sales
yearly_sales = (
    sales_data.groupby(["year", "powertrain"])["value"]
    .sum()
    .reset_index()
)

# Create line chart
plt.figure(figsize=(13, 7))

colors = ["#7C3AED", "#F97316", "#0EA5E9", "#14B8A6"]

for i, powertrain in enumerate(yearly_sales["powertrain"].unique()):
    temp = yearly_sales[
        yearly_sales["powertrain"] == powertrain
    ]

    plt.plot(
        temp["year"],
        temp["value"],
        marker="o",
        linewidth=2.5,
        markersize=7,
        color=colors[i % len(colors)],
        label=powertrain
    )

plt.title(
    "Global EV Sales Trend by Powertrain",
    fontsize=17,
    fontweight="bold",
    pad=20
)

plt.xlabel("Year", fontsize=12)
plt.ylabel(f"EV Sales ({selected_unit})", fontsize=12)

plt.legend(title="Powertrain")
plt.grid(linestyle="--", alpha=0.3)

plt.tight_layout()
plt.show()

# %%
# Check EV adoption related parameters

adoption_parameters = df[
    df["parameter"].str.contains(
        "adoption", case=False, na=False
    )
]["parameter"].unique()

print("Available Adoption Parameters:")
print(adoption_parameters)

# %%
import matplotlib.pyplot as plt
import pandas as pd

adoption_data = df[
    df["parameter"].str.contains(
        "adoption", case=False, na=False
    )
].copy()

if adoption_data.empty:
    print("No EV adoption parameter found. Check available parameters.")
else:
    selected_parameter = adoption_data["parameter"].value_counts().index[0]

    adoption_data = adoption_data[
        adoption_data["parameter"] == selected_parameter
    ]

    selected_unit = adoption_data["unit"].mode()[0]

    adoption_data = adoption_data[
        adoption_data["unit"] == selected_unit
    ]

    yearly_adoption = (
        adoption_data.groupby("year")["value"]
        .mean()
        .sort_index()
    )

    plt.figure(figsize=(12, 7))

    plt.plot(
        yearly_adoption.index,
        yearly_adoption.values,
        marker="o",
        linewidth=3,
        markersize=8,
        color="#7C3AED"
    )

    plt.fill_between(
        yearly_adoption.index,
        yearly_adoption.values,
        alpha=0.15,
        color="#7C3AED"
    )

    plt.title(
        "Year-wise EV Adoption Growth",
        fontsize=17,
        fontweight="bold"
    )

    plt.xlabel("Year")
    plt.ylabel(f"Adoption Value ({selected_unit})")

    plt.grid(linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.show()

# %%
import matplotlib.pyplot as plt

# Count records by category
category_counts = df["category"].value_counts()

# Create color palette
colors = [
    "#7C3AED", "#F97316", "#0EA5E9",
    "#14B8A6", "#EAB308", "#EC4899",
    "#6366F1", "#F43F5E"
]

# Create chart
plt.figure(figsize=(12, 7))

bars = plt.bar(
    category_counts.index.astype(str),
    category_counts.values,
    color=colors[:len(category_counts)]
)

# Add data labels
for bar in bars:
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{int(bar.get_height()):,}",
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold"
    )

plt.title(
    "EV Dataset Category Distribution",
    fontsize=17,
    fontweight="bold",
    pad=20
)

plt.xlabel("EV Categories", fontsize=12)
plt.ylabel("Number of Records", fontsize=12)

plt.xticks(rotation=30, ha="right")
plt.grid(axis="y", linestyle="--", alpha=0.3)

plt.tight_layout()
plt.show()

# %%
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Create dashboard dataset
dashboard_data = df.copy()

# Prepare data
selected_parameter = dashboard_data["parameter"].value_counts().index[0]

filtered_data = dashboard_data[
    dashboard_data["parameter"] == selected_parameter
].copy()

selected_unit = filtered_data["unit"].mode()[0]

filtered_data = filtered_data[
    filtered_data["unit"] == selected_unit
]

# Create dashboard layout
fig, axes = plt.subplots(2, 2, figsize=(18, 12))

fig.suptitle(
    "ELECTRIC VEHICLE MARKET ANALYSIS DASHBOARD",
    fontsize=21,
    fontweight="bold",
    y=1.02
)

# 1. Powertrain Distribution
powertrain_counts = dashboard_data["powertrain"].value_counts()

axes[0, 0].pie(
    powertrain_counts,
    labels=powertrain_counts.index,
    autopct="%1.1f%%",
    startangle=90,
    colors=sns.color_palette("bright", len(powertrain_counts)),
    wedgeprops={"edgecolor": "white"}
)

axes[0, 0].set_title(
    "Powertrain Distribution",
    fontsize=14,
    fontweight="bold"
)

# 2. Top 10 Countries by Record Count
top_countries = (
    dashboard_data["region_country"]
    .value_counts()
    .head(10)
)

sns.barplot(
    x=top_countries.values,
    y=top_countries.index,
    hue=top_countries.index,
    palette="viridis",
    legend=False,
    ax=axes[0, 1]
)

axes[0, 1].set_title(
    "Top 10 Countries by Records",
    fontsize=14,
    fontweight="bold"
)

axes[0, 1].set_xlabel("Number of Records")
axes[0, 1].set_ylabel("Country")

# 3. Year-wise Trend
yearly_trend = (
    filtered_data.groupby("year")["value"]
    .mean()
    .sort_index()
)

axes[1, 0].plot(
    yearly_trend.index,
    yearly_trend.values,
    marker="o",
    linewidth=2.5,
    color="#7C3AED"
)

axes[1, 0].set_title(
    f"Year-wise Trend ({selected_parameter})",
    fontsize=14,
    fontweight="bold"
)

axes[1, 0].set_xlabel("Year")
axes[1, 0].set_ylabel(f"Average Value ({selected_unit})")
axes[1, 0].grid(alpha=0.3)

# 4. Category Distribution
category_counts = dashboard_data["category"].value_counts()

sns.barplot(
    x=category_counts.index,
    y=category_counts.values,
    hue=category_counts.index,
    palette="Set2",
    legend=False,
    ax=axes[1, 1]
)

axes[1, 1].set_title(
    "EV Category Distribution",
    fontsize=14,
    fontweight="bold"
)

axes[1, 1].set_xlabel("Category")
axes[1, 1].set_ylabel("Number of Records")
axes[1, 1].tick_params(axis="x", rotation=25)

# Final formatting
plt.tight_layout()

plt.savefig(
    "EV_Market_Analysis_Dashboard.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# %%


# %%


# %%



