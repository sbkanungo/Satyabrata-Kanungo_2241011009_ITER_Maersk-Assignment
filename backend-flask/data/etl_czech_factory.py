import os
import csv
import re

DATA_DIR = "czech_factory"
OUTPUT_FILE = "czech_factory_clean.csv"

# Regex for timestamp
timestamp_pattern = re.compile(r'\+CCLK: "(\d{2})/(\d{2})/(\d{2}),(\d{2}):(\d{2}):(\d{2})\+00"')

def parse_txt_file(filepath, location):
    rows = []
    current_timestamp = None

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        lines = [line.strip() for line in f]

    for i, line in enumerate(lines):
        # Check for timestamp
        ts_match = timestamp_pattern.search(line)
        if ts_match:
            yy, mm, dd, HH, MM, SS = ts_match.groups()
            current_timestamp = f"20{yy}-{mm}-{dd} {HH}:{MM}:{SS}"
            continue

        # Look for LTE line
        if line.startswith('+QENG: "LTE"') and current_timestamp:
            parts = line.split(",")
            try:
                cellid = parts[4]
                pci = parts[5]
                rsrp = parts[11]
                rsrq = parts[12]
                sinr = parts[13]
                rows.append([location, current_timestamp, pci, rsrp, rsrq, sinr, cellid])
            except IndexError:
                continue

    return rows

def main():
    all_rows = []
    for root, _, files in os.walk(DATA_DIR):
        for file in files:
            if file.endswith(".txt"):
                filepath = os.path.join(root, file)
                location = os.path.basename(root)
                rows = parse_txt_file(filepath, location)
                if rows:
                    all_rows.extend(rows)
                print(f"Processed: {filepath}")

    if all_rows:
        with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["location", "timestamp", "pci", "rsrp", "rsrq", "sinr", "cellId"])
            writer.writerows(all_rows)

        print(f"\n✅ Combined dataset saved to: {os.path.abspath(OUTPUT_FILE)}")
        print(f"Total records: {len(all_rows)}")
    else:
        print("❌ No valid data found.")

if __name__ == "__main__":
    main()
