# This script loads environment variables from a .env file, downloads or locates dataset_sin_spam.csv from the Bitcoin Twitter Sentiment Dataset (2013-2023)
# via kagglehub, reads a 20-row sample with pandas, and prints the dataset columns along with non-missing values for each of the first 20 tweets.

from dotenv import load_dotenv
import kagglehub
import pandas as pd

load_dotenv()

DATASET = "andreapenasmartinez/bitcoin-twitter-sentiment-dataset-20132023"
FILE = "dataset_sin_spam.csv"

path = kagglehub.dataset_download(DATASET, path=FILE)
print("Saved at:", path)

df = pd.read_csv(path, nrows=20, low_memory=False)
print("Columns:", list(df.columns), "\n")

for i, row in df.iterrows():
    print(f"--- Tweet {i + 1} ---")
    for col in df.columns:
        if pd.notna(row[col]):
            print(f"{col}: {row[col]}")
    print()