import pandas as pd
from pathlib import Path

# ==========================================
# PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "steam_games_2026.csv"
OUTPUT_FILE = BASE_DIR / "data" / "cleaned_games.csv"

# ==========================================
# CHECK IF DATASET EXISTS
# ==========================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Dataset not found:\n{INPUT_FILE}")

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv(INPUT_FILE)

print("=" * 50)
print("DATASET LOADED SUCCESSFULLY")
print("=" * 50)
print(f"Original Shape : {df.shape}")

# ==========================================
# REMOVE UNWANTED COLUMNS
# ==========================================

columns_to_drop = ["AppID", "Steam_Deck_Status"]

existing_columns = [col for col in columns_to_drop if col in df.columns]

if existing_columns:
    df.drop(columns=existing_columns, inplace=True)
    print(f"\nRemoved Columns : {existing_columns}")
else:
    print("\nNo columns removed.")

# ==========================================
# HANDLE MISSING VALUES
# ==========================================

if "Release_Date" in df.columns:
    df["Release_Date"] = df["Release_Date"].fillna("Unknown")

if "All_Tags" in df.columns:
    df["All_Tags"] = df["All_Tags"].fillna("")

# ==========================================
# REMOVE DUPLICATES
# ==========================================

duplicates_removed = df.duplicated().sum()

df.drop_duplicates(inplace=True)
df.reset_index(drop=True, inplace=True)

# ==========================================
# SAVE CLEAN DATASET
# ==========================================

df.to_csv(OUTPUT_FILE, index=False)

# ==========================================
# SUMMARY
# ==========================================

print("\nCleaning Completed Successfully!")
print("-" * 50)
print(f"Final Shape        : {df.shape}")
print(f"Duplicates Removed : {duplicates_removed}")
print(f"Output File        : {OUTPUT_FILE}")
print("=" * 50)