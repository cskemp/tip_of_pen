###### 200 character mapping.json creation #######
# ----------------------------------
import json
import pandas as pd
mapping_list = []
df = pd.read_excel("preprocessing/character_id.xlsx") #import 200 characters in TOP experiments
for idx, row in df.iterrows(): # put xlsx info into mapping list
    mapping_list.append({
        "index": int(idx),
        "item": int(row["Item"]),
        "character": row["Character"],
        "word": row["Word"],           
        "wav_file": row["wav_file_name"]
})
with open("preprocessing/mapping.json", "w", encoding="utf-8") as f: # save mapping.list into mapping.json
    json.dump(mapping_list, f, ensure_ascii=False, indent=4)  
for m in mapping_list[:5]:
    print(m)
