import os
import csv

folder = "data/raw/train/stock_data"

lengths = {}

for file in os.listdir(folder):
    if not file.endswith(".csv"):
        continue

    path = os.path.join(folder, file)

    with open(path, "r", encoding="utf-8") as f:
        reader = list(csv.reader(f))
        lengths[file] = len(reader) - 1  # minus header

# پیدا کردن فایل‌هایی که طول داده متفاوت دارند
print("\n📌 Record lengths:")
for f, l in lengths.items():
    print(f"{f}: {l}")

print("\n🔍 Searching for anomalies...")
baseline = max(set(lengths.values()), key=list(lengths.values()).count)

for f, l in lengths.items():
    if l != baseline:
        print(f"\n❌ {f} has {l} records (expected {baseline})")
