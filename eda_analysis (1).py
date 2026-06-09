# ============================================================
# Exploratory Data Analysis (EDA) Project
# Dataset: Retail Sales Data
# Author: Hasini
# Internship: Thiranex Data Science Internship
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ── Style ────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({'figure.dpi': 120, 'font.size': 11})

# ── 1. Create / Load Dataset ─────────────────────────────────
np.random.seed(42)
n = 500

categories   = ['Electronics', 'Clothing', 'Groceries', 'Books', 'Sports']
regions      = ['North', 'South', 'East', 'West']
payment_methods = ['Credit Card', 'Cash', 'UPI', 'Debit Card']

data = {
    'Transaction_ID': range(1001, 1001 + n),
    'Date': pd.date_range('2023-01-01', periods=n, freq='D').strftime('%Y-%m-%d'),
    'Category':      np.random.choice(categories,      n, p=[0.25, 0.20, 0.30, 0.10, 0.15]),
    'Region':        np.random.choice(regions,         n),
    'Payment_Method':np.random.choice(payment_methods, n),
    'Units_Sold':    np.random.randint(1, 50, n),
    'Unit_Price':    np.round(np.random.uniform(10, 500, n), 2),
    'Discount_Pct':  np.round(np.random.uniform(0, 30, n), 1),
    'Customer_Age':  np.random.randint(18, 70, n),
    'Customer_Rating': np.round(np.random.uniform(1, 5, n), 1),
}

df = pd.DataFrame(data)
df['Revenue'] = np.round(df['Units_Sold'] * df['Unit_Price'] * (1 - df['Discount_Pct'] / 100), 2)

# Introduce some missing values
df.loc[np.random.choice(n, 15, replace=False), 'Customer_Rating'] = np.nan
df.loc[np.random.choice(n, 8,  replace=False), 'Discount_Pct']    = np.nan

df.to_csv('./retail_sales.csv', index=False)
print("Dataset created:", df.shape)

# ── 2. Basic Info ─────────────────────────────────────────────
print("\n=== DATASET INFO ===")
print(df.dtypes)
print("\n=== MISSING VALUES ===")
print(df.isnull().sum())
print("\n=== STATISTICAL SUMMARY ===")
print(df.describe().round(2))

# ── 3. Handle Missing Values ─────────────────────────────────
df['Customer_Rating'].fillna(df['Customer_Rating'].median(), inplace=True)
df['Discount_Pct'].fillna(df['Discount_Pct'].mean(), inplace=True)
print("\nMissing values after cleaning:", df.isnull().sum().sum())

# ── 4. Univariate Analysis ────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Univariate Analysis – Retail Sales Data', fontsize=15, fontweight='bold')

# Revenue distribution
axes[0,0].hist(df['Revenue'], bins=30, color='steelblue', edgecolor='white')
axes[0,0].set_title('Revenue Distribution'); axes[0,0].set_xlabel('Revenue (₹)')

# Units Sold
axes[0,1].hist(df['Units_Sold'], bins=20, color='coral', edgecolor='white')
axes[0,1].set_title('Units Sold Distribution'); axes[0,1].set_xlabel('Units Sold')

# Customer Age
axes[0,2].hist(df['Customer_Age'], bins=20, color='mediumseagreen', edgecolor='white')
axes[0,2].set_title('Customer Age Distribution'); axes[0,2].set_xlabel('Age')

# Category counts
cat_counts = df['Category'].value_counts()
axes[1,0].bar(cat_counts.index, cat_counts.values, color='mediumpurple', edgecolor='white')
axes[1,0].set_title('Transactions by Category'); axes[1,0].tick_params(axis='x', rotation=15)

# Region counts
reg_counts = df['Region'].value_counts()
axes[1,1].bar(reg_counts.index, reg_counts.values, color='goldenrod', edgecolor='white')
axes[1,1].set_title('Transactions by Region')

# Customer Rating
axes[1,2].hist(df['Customer_Rating'], bins=15, color='tomato', edgecolor='white')
axes[1,2].set_title('Customer Rating Distribution'); axes[1,2].set_xlabel('Rating (1–5)')

plt.tight_layout()
plt.savefig('./fig1_univariate.png', bbox_inches='tight')
plt.close()
print("Saved fig1_univariate.png")

# ── 5. Bivariate Analysis ─────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Bivariate Analysis – Revenue Relationships', fontsize=14, fontweight='bold')

# Revenue by Category (boxplot)
df.boxplot(column='Revenue', by='Category', ax=axes[0,0], patch_artist=True)
axes[0,0].set_title('Revenue by Category'); axes[0,0].set_xlabel('')
plt.sca(axes[0,0]); plt.xticks(rotation=15)

# Revenue by Region (bar)
rev_region = df.groupby('Region')['Revenue'].mean().sort_values(ascending=False)
axes[0,1].bar(rev_region.index, rev_region.values, color='steelblue', edgecolor='white')
axes[0,1].set_title('Avg Revenue by Region'); axes[0,1].set_ylabel('Avg Revenue (₹)')

# Units Sold vs Revenue (scatter)
axes[1,0].scatter(df['Units_Sold'], df['Revenue'], alpha=0.4, color='coral', s=30)
axes[1,0].set_title('Units Sold vs Revenue'); axes[1,0].set_xlabel('Units Sold'); axes[1,0].set_ylabel('Revenue (₹)')

# Discount vs Revenue
axes[1,1].scatter(df['Discount_Pct'], df['Revenue'], alpha=0.4, color='mediumpurple', s=30)
axes[1,1].set_title('Discount % vs Revenue'); axes[1,1].set_xlabel('Discount (%)'); axes[1,1].set_ylabel('Revenue (₹)')

plt.tight_layout()
plt.savefig('./fig2_bivariate.png', bbox_inches='tight')
plt.close()
print("Saved fig2_bivariate.png")

# ── 6. Correlation Heatmap ────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 7))
numeric_df = df[['Units_Sold', 'Unit_Price', 'Discount_Pct', 'Customer_Age', 'Customer_Rating', 'Revenue']]
corr = numeric_df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', mask=mask,
            linewidths=0.5, ax=ax, annot_kws={'size': 11})
ax.set_title('Correlation Heatmap – Numerical Features', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('./fig3_correlation.png', bbox_inches='tight')
plt.close()
print("Saved fig3_correlation.png")

# ── 7. Multivariate – Revenue by Category & Region ───────────
pivot = df.pivot_table(values='Revenue', index='Category', columns='Region', aggfunc='mean').round(2)
fig, ax = plt.subplots(figsize=(10, 6))
sns.heatmap(pivot, annot=True, fmt='.0f', cmap='YlGnBu', linewidths=0.5, ax=ax)
ax.set_title('Average Revenue: Category × Region', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('./fig4_category_region.png', bbox_inches='tight')
plt.close()
print("Saved fig4_category_region.png")

# ── 8. Monthly Revenue Trend ──────────────────────────────────
df['Date'] = pd.to_datetime(df['Date'])
df['Month'] = df['Date'].dt.to_period('M')
monthly = df.groupby('Month')['Revenue'].sum().reset_index()
monthly['Month_str'] = monthly['Month'].astype(str)

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(monthly['Month_str'], monthly['Revenue'], marker='o', linewidth=2, color='steelblue')
ax.fill_between(monthly['Month_str'], monthly['Revenue'], alpha=0.2, color='steelblue')
ax.set_title('Monthly Revenue Trend (2023)', fontsize=13, fontweight='bold')
ax.set_xlabel('Month'); ax.set_ylabel('Total Revenue (₹)')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('./fig5_monthly_trend.png', bbox_inches='tight')
plt.close()
print("Saved fig5_monthly_trend.png")

# ── 9. Outlier Detection ──────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle('Outlier Detection – Box Plots', fontsize=13, fontweight='bold')

for ax, col, color in zip(axes, ['Revenue', 'Units_Sold', 'Unit_Price'],
                                  ['steelblue', 'coral', 'mediumseagreen']):
    ax.boxplot(df[col].dropna(), patch_artist=True,
               boxprops=dict(facecolor=color, alpha=0.6))
    ax.set_title(col); ax.set_xlabel(col)

plt.tight_layout()
plt.savefig('./fig6_outliers.png', bbox_inches='tight')
plt.close()
print("Saved fig6_outliers.png")

# ── 10. Payment Method Analysis ───────────────────────────────
pay_rev = df.groupby('Payment_Method')['Revenue'].sum().sort_values(ascending=False)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('Payment Method Analysis', fontsize=13, fontweight='bold')

axes[0].pie(pay_rev.values, labels=pay_rev.index, autopct='%1.1f%%',
            colors=['steelblue','coral','mediumseagreen','goldenrod'])
axes[0].set_title('Revenue Share by Payment')

pay_count = df['Payment_Method'].value_counts()
axes[1].bar(pay_count.index, pay_count.values, color='mediumpurple', edgecolor='white')
axes[1].set_title('Transaction Count by Payment'); axes[1].tick_params(axis='x', rotation=15)

plt.tight_layout()
plt.savefig('./fig7_payment.png', bbox_inches='tight')
plt.close()
print("Saved fig7_payment.png")

# ── 11. Key Insights Summary ──────────────────────────────────
print("\n" + "="*55)
print("KEY INSIGHTS")
print("="*55)
print(f"Total Transactions  : {len(df)}")
print(f"Total Revenue       : ₹{df['Revenue'].sum():,.2f}")
print(f"Avg Revenue/Trans   : ₹{df['Revenue'].mean():,.2f}")
print(f"Top Category        : {df.groupby('Category')['Revenue'].sum().idxmax()}")
print(f"Top Region          : {df.groupby('Region')['Revenue'].sum().idxmax()}")
print(f"Top Payment Method  : {df.groupby('Payment_Method')['Revenue'].sum().idxmax()}")
print(f"Highest Corr w/ Rev : Units_Sold ({corr['Revenue'].drop('Revenue').abs().idxmax()})")
print(f"Avg Customer Rating : {df['Customer_Rating'].mean():.2f} / 5")

# IQR-based outlier count
Q1, Q3 = df['Revenue'].quantile([0.25, 0.75])
IQR = Q3 - Q1
outliers = df[(df['Revenue'] < Q1 - 1.5*IQR) | (df['Revenue'] > Q3 + 1.5*IQR)]
print(f"Revenue Outliers    : {len(outliers)} rows ({len(outliers)/n*100:.1f}%)")
print("="*55)

print("\n✅ All figures saved. Ready for report!")
