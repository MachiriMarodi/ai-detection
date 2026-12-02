import os
import csv
import json
import argparse

DATASETS = [
    ("image_dataset.csv", "image_dataset.jsonl"),
    ("video_dataset.csv", "video_dataset.jsonl"),
]

def upsert_record(record, jsonl_path, csv_path, key="filename"):
    """Inserts or updates a record in both JSONL and CSV datasets, preventing duplicates."""
    records_by_key = {}

    # Load existing records (prefer JSONL as source of truth, fallback to CSV)
    if os.path.exists(jsonl_path):
        with open(jsonl_path, "r", encoding="utf-8") as jf:
            for line in jf:
                line = line.strip()
                if line:
                    row = json.loads(line)
                    records_by_key[row[key]] = row
    elif os.path.exists(csv_path):
        with open(csv_path, "r", newline="", encoding="utf-8") as cf:
            for row in csv.DictReader(cf):
                records_by_key[row[key]] = row

    # Insert or overwrite the target key with the latest extraction
    records_by_key[record[key]] = record
    all_rows = list(records_by_key.values())

    # Rewrite deduplicated JSONL
    with open(jsonl_path, "w", encoding="utf-8") as jf:
        for row in all_rows:
            jf.write(json.dumps(row) + "\n")

    # Rewrite deduplicated CSV preserving all field headers
    if all_rows:
        fieldnames = list(all_rows[0].keys())
        for row in all_rows[1:]:
            for k in row.keys():
                if k not in fieldnames:
                    fieldnames.append(k)
        with open(csv_path, "w", newline="", encoding="utf-8") as cf:
            writer = csv.DictWriter(cf, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)

def clean_existing_datasets(key="filename"):
    """Scans existing CSV and JSONL files and removes duplicate rows."""
    for csv_path, jsonl_path in DATASETS:
        raw_rows = []
        if os.path.exists(jsonl_path):
            with open(jsonl_path, "r", encoding="utf-8") as jf:
                for line in jf:
                    if line.strip():
                        raw_rows.append(json.loads(line))
        elif os.path.exists(csv_path):
            with open(csv_path, "r", newline="", encoding="utf-8") as cf:
                raw_rows = list(csv.DictReader(cf))
        else:
            print(f"[Skip] Neither {csv_path} nor {jsonl_path} exists yet.")
            continue

        before_count = len(raw_rows)
        deduped = {}
        for row in raw_rows:
            deduped[row[key]] = row  # keeps the most recent entry per filename
        clean_rows = list(deduped.values())
        after_count = len(clean_rows)

        if clean_rows:
            with open(jsonl_path, "w", encoding="utf-8") as jf:
                for row in clean_rows:
                    jf.write(json.dumps(row) + "\n")

            fieldnames = list(clean_rows[0].keys())
            with open(csv_path, "w", newline="", encoding="utf-8") as cf:
                writer = csv.DictWriter(cf, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(clean_rows)

        removed = before_count - after_count
        print(f"[Cleaned] {csv_path} & {jsonl_path}: {before_count} rows -> {after_count} unique rows ({removed} duplicates removed)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Deduplicate image and video feature datasets.")
    parser.add_argument("--key", default="filename", help="Column name to deduplicate on (default: filename)")
    args = parser.parse_args()
    clean_existing_datasets(key=args.key)
