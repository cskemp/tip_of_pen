import json
import csv

input_file  = "preprocessing/CLD_dicts_embedding/word_centric_dict.json"
output_file = "preprocessing/CLD_dicts_embedding/tokens_CLD.csv"

# Load the JSON dictionary
with open(input_file, "r", encoding="utf-8") as f:
    data = json.load(f)

# Flatten: one row per character entry
rows = []
for word, info in data.items():
    frequency  = info.get("frequency", None)
    characters = info.get("characters", [])
    for char_entry in characters:
        rows.append({
            "word":      word,
            "frequency": frequency,
            "char":      char_entry.get("char",     ""),
            "pinyin":    char_entry.get("pinyin",   ""),
            "position":  char_entry.get("position", ""),
        })

# Write to CSV (utf-8-sig for Excel compatibility with Chinese characters)
with open(output_file, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["word", "frequency", "char", "pinyin", "position"])
    writer.writeheader()
    writer.writerows(rows)
