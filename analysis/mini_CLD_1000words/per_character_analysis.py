import pandas as pd
import os

# ==========================================
# 1. CONFIGURATION
# ==========================================
# input file: evaluation results of each sample
INPUT_CSV_PATH = "analysis/mini_CLD_1000words/evaluation_report_1000words.csv"
# output file: aggregated statistics per character
OUTPUT_CSV_PATH = "analysis/mini_CLD_1000words/report_per_character.csv"


def main():
    print(f"📂 Loading evaluation results from {INPUT_CSV_PATH}...")
    
    if not os.path.exists(INPUT_CSV_PATH):
        print(f"❌ Error: File not found at {INPUT_CSV_PATH}")
        return

    df = pd.read_csv(INPUT_CSV_PATH)
    print(f"   - Loaded {len(df)} samples.")

    # ==========================================
    # 2. AGGREGATION
    # ==========================================
    print("🚀 Aggregating statistics per character...")
    
    # sorted by 'Target Char' 
    # Frequency: weight of the character in the dictionary
    char_stats = df.groupby('Target Char').agg({
        'Frequency': 'sum',                   # sum of frequencies of characters in all words
        'Is Correct': ['count', 'mean'],      # count= occurrences, mean=accuracy
        'Entropy': 'mean',                    
        'Prob Gap': 'mean',                   
        'Target Rank': 'mean',                
        'Logit Gap': 'mean'
    })

    # 3. name of columns
    char_stats.columns = [
        'Char_Freq_Sum',   
        'Occurrence_Count',    
        'Accuracy',        
        'Avg_Entropy',     
        'Avg_Prob_Gap',    
        'Avg_Rank',        
        'Avg_Logit_Gap'    
    ]
    
    char_stats = char_stats.reset_index()

    # 4. rounding (4 decimal places)
    char_stats['Char_Freq_Sum'] = char_stats['Char_Freq_Sum'].round(4)
    char_stats['Accuracy'] = char_stats['Accuracy'].round(4)
    char_stats['Avg_Entropy'] = char_stats['Avg_Entropy'].round(4)
    char_stats['Avg_Prob_Gap'] = char_stats['Avg_Prob_Gap'].round(4)
    char_stats['Avg_Rank'] = char_stats['Avg_Rank'].round(4)
    char_stats['Avg_Logit_Gap'] = char_stats['Avg_Logit_Gap'].round(4)


    # ==========================================
    # 3. SAVE
    # ==========================================
    os.makedirs(os.path.dirname(OUTPUT_CSV_PATH), exist_ok=True)
    char_stats.to_csv(OUTPUT_CSV_PATH, index=False, encoding='utf-8-sig')
    
    print("\n" + "="*40)
    print("📊 MASTER TABLE GENERATED (CORRECTED FREQ)")
    print("="*40)
    print(f"Total Unique Characters: {len(char_stats)}")
    print(f"Saved to: {OUTPUT_CSV_PATH}")
    print("="*40)
    
    print("\n👀 Preview (Lowest Weighted Characters):")
    print(char_stats.head(5).to_string(index=False))

if __name__ == "__main__":
    main()