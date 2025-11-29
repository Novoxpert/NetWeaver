import os
import csv

folder = "data/raw/train/stock_data"

EXPECTED_COLUMNS = 70
BAD_LINES = 0

print("🔍 Checking CSV files...")

def is_float(x):
    try:
        float(x)
        return True
    except:
        return False

for file in os.listdir(folder):
    if not file.endswith(".csv"):
        continue

    path = os.path.join(folder, file)
    print("\n➡️ Checking:", path)

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for i, row in enumerate(reader, start=1):

            # skip header
            if i == 1:
                continue

            # 1) check column count
            if len(row) != EXPECTED_COLUMNS:
                print(f"\n❌ Column count error in {file} at line {i}")
                print(f"   Expected {EXPECTED_COLUMNS}, got {len(row)}")
                print("   Row:", row)
                BAD_LINES += 1
                continue

            # 2) validate float columns
            # Date = row[0]
            # OHLCV = row[1:6]
            # Embeddings = row[6:70]
            bad_float = False
            for col_idx, value in enumerate(row[1:], start=1):
                if not is_float(value):
                    print(f"\n❌ Non-float value in {file} at line {i}, column {col_idx}")
                    print("   Value:", value)
                    print("   Full row:", row)
                    bad_float = True
                    BAD_LINES += 1
                    break

print("\n==============================")
print(f"🔎 Total broken lines found: {BAD_LINES}")
print("==============================")
