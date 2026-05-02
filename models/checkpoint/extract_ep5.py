import pandas as pd

files = {
    "full": "models/checkpoint/evaluation_CLD_simple_ep20_min1_lr4_hidden22.csv",
    "meaning": "models/checkpoint/evaluation_CLD_meaning-only_ep20_hidden22.csv",
    "sound": "models/checkpoint/evaluation_CLD_sound-only_ep20_hidden22.csv"
}

for model_type, file_path in files.items():
    df = pd.read_csv(file_path)
    filtered = df[df['Epoch'] == 5]
    filtered.to_csv(f"data/ablation/{model_type}_hidden22_ep5.csv", index=False)