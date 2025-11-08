# Import necessary libraries
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, sum, count, avg, year, month, to_timestamp

# Initialize Spark Session
# Configure Spark to allocate sufficient memory for local testing
spark = (
    SparkSession.builder
    .appName("CodTech_BigDataAnalysis_Task1_VSCode")
    .config("spark.driver.memory", "4g") # Allocate 4GB of memory to the driver (adjust as needed)
    .getOrCreate()
)

print("✅ Spark Session Initialized Successfully!")


# --- SIMULATION OF LARGE DATASET CREATION (1 Million Rows) ---
import pandas as pd
import numpy as np
import os

N_ROWS = 1_000_000 # 1 million transactions
np.random.seed(42)

data = {
    'transaction_id': range(1, N_ROWS + 1),
    'timestamp': pd.to_datetime('2024-01-01') + pd.to_timedelta(np.random.randint(0, 365, N_ROWS), unit='D'),
    'product_category': np.random.choice(['Electronics', 'Apparel', 'Books', 'Home Goods', 'Groceries'], N_ROWS),
    'amount': np.round(np.random.lognormal(mean=2, sigma=0.8, size=N_ROWS), 2) * 10,
    'customer_id': np.random.randint(10000, 20000, N_ROWS),
    'region': np.random.choice(['North', 'South', 'East', 'West'], N_ROWS),
}

pdf = pd.DataFrame(data)
pdf['timestamp'] = pdf['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')

# Introduce some missing values for the cleaning step
pdf.loc[pdf.sample(frac=0.01).index, 'amount'] = None
pdf.loc[pdf.sample(frac=0.005).index, 'region'] = None

# Define file path and save as Parquet
FILE_PATH = "simulated_big_data.parquet"
pdf.to_parquet(FILE_PATH, index=False)

print(f"Dataset saved to: {os.path.abspath(FILE_PATH)}")
print(f"Simulated {N_ROWS} records created.")
# --- END OF SIMULATION ---


# A. Data Loading
print(f"Loading data from: {FILE_PATH}...")
df = spark.read.parquet(FILE_PATH)
print("Data loading complete.")

# B. Initial Checks
print("\n--- Schema and Total Records ---")
df.printSchema()
print(f"Total Records to Process: {df.count()}")
df.show(3, truncate=False)

# C. Data Cleaning and Handling Missing Values
# Count missing values
print("\n--- Missing Value Count ---")
df.select(*(sum(col(c).isNull().cast("int")).alias(c) for c in df.columns)).show()

# 1. Drop rows with missing 'region'
df_cleaned = df.dropna(subset=['region'])

# 2. Fill missing 'amount' with the mean (distributed calculation)
avg_amount = df_cleaned.select(avg(col('amount'))).collect()[0][0]
df_cleaned = df_cleaned.fillna({'amount': avg_amount})

# D. Feature Engineering
# Convert timestamp and extract Month for analysis
df_prepared = (
    df_cleaned
    .withColumn("timestamp", to_timestamp(col("timestamp"), "yyyy-MM-dd HH:mm:ss"))
    .withColumn("transaction_month", month(col("timestamp")))
)
print(f"\nRecords after cleaning: {df_prepared.count()}")


# A. Data Loading
print(f"Loading data from: {FILE_PATH}...")
df = spark.read.parquet(FILE_PATH)
print("Data loading complete.")

# B. Initial Checks
print("\n--- Schema and Total Records ---")
df.printSchema()
print(f"Total Records to Process: {df.count()}")
df.show(3, truncate=False)

# C. Data Cleaning and Handling Missing Values
# Count missing values
print("\n--- Missing Value Count ---")
df.select(*(sum(col(c).isNull().cast("int")).alias(c) for c in df.columns)).show()

# 1. Drop rows with missing 'region'
df_cleaned = df.dropna(subset=['region'])

# 2. Fill missing 'amount' with the mean (distributed calculation)
avg_amount = df_cleaned.select(avg(col('amount'))).collect()[0][0]
df_cleaned = df_cleaned.fillna({'amount': avg_amount})

# D. Feature Engineering
# Convert timestamp and extract Month for analysis
df_prepared = (
    df_cleaned
    .withColumn("timestamp", to_timestamp(col("timestamp"), "yyyy-MM-dd HH:mm:ss"))
    .withColumn("transaction_month", month(col("timestamp")))
)
print(f"\nRecords after cleaning: {df_prepared.count()}")

print("\n--- INSIGHT 1: Top 5 Bestselling Product Categories by Revenue ---")
top_categories = (
    df_prepared.groupBy("product_category")
    .agg(
        sum("amount").alias("Total_Revenue"),
        count("transaction_id").alias("Total_Transactions")
    )
    .orderBy(col("Total_Revenue").desc())
    .limit(5)
)

top_categories.show()

# Convert to Pandas for visualization in VS Code (optional, for plotting)
# top_categories_pd = top_categories.toPandas()
# import matplotlib.pyplot as plt
# plt.figure(figsize=(10, 6))
# plt.bar(top_categories_pd['product_category'], top_categories_pd['Total_Revenue'])
# plt.title('Top 5 Categories by Revenue')
# plt.show()


print("\n--- INSIGHT 3: Regional Sales and Unique Customer Count ---")
regional_analysis = (
    df_prepared.groupBy("region")
    .agg(
        sum("amount").alias("Regional_Revenue"),
        count(col("customer_id").distinct()).alias("Unique_Customers") # Demonstrating a complex, distinct count
    )
    .orderBy(col("Regional_Revenue").desc())
)

regional_analysis.show()








