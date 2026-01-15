import json
import random
import math
import os

# ================= Configuration =================
INPUT_FILE = "preprocessing/CLD_dicts_embedding/word_centric_dict.json" # Full CLD dictionary file path
OUTPUT_FILE = "models/mini_CLD_1000words/mini_1000_dict.json"           # 1000 ranking words dataset output file path

NUM_RANKS = 10          # 分成多少个等级 (Deciles)
SAMPLES_PER_RANK = 100  # 每个等级抽多少个词
SEED = 42
# ================================================

def make_stratified_dataset():
    print(f"📖 Loading dictionary from {INPUT_FILE}...")
    if not os.path.exists(INPUT_FILE):
        print(f"❌ Error: File {INPUT_FILE} not found!")
        return

    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        full_data = json.load(f)
    
    # 1. 提取所有词及其频率，格式: (word, freq)
    word_freq_list = []
    for word, info in full_data.items():
        # 防止有的词没有 frequency 字段
        freq = info.get('frequency', 0.0) 
        word_freq_list.append((word, freq))
    
    total_words = len(word_freq_list)
    print(f"   Total words in dictionary: {total_words}")
    
    # 2. 按频率从高到低排序
    # reverse=True 表示降序 (Rank 1 = 最高频)
    word_freq_list.sort(key=lambda x: x[1], reverse=True)
    
    # 3. 计算每个 Rank 的容量 (分桶)
    chunk_size = math.ceil(total_words / NUM_RANKS)
    
    final_dict = {}
    print(f"\n📊 Stratified Sampling ({NUM_RANKS} Ranks, {SAMPLES_PER_RANK} samples each):")
    print(f"{'-'*60}")
    print(f"{'Rank':<6} | {'Range (Freq)':<20} | {'Pool Size':<10} | {'Sampled'}")
    print(f"{'-'*60}")

    random.seed(SEED)
    
    for i in range(NUM_RANKS):
        # 确定当前 Rank 的切片范围
        start_idx = i * chunk_size
        end_idx = min((i + 1) * chunk_size, total_words)
        
        # 获取当前 Rank 的所有候选词
        rank_pool = word_freq_list[start_idx : end_idx]
        
        if not rank_pool:
            continue
            
        # 获取该 Rank 的频率范围 (用于展示)
        max_f = rank_pool[0][1]      # 因为是降序，第一个最大
        min_f = rank_pool[-1][1]     # 最后一个最小
        
        # 4. 在当前 Rank 内随机抽取
        # 如果池子里的词不够抽(比如只有50个)，就全拿走
        current_k = min(SAMPLES_PER_RANK, len(rank_pool))
        selected_tuples = random.sample(rank_pool, current_k)
        
        # 将抽到的词加入最终字典
        for w, f in selected_tuples:
            final_dict[w] = full_data[w]
            
        print(f"#{i+1:<5} | {max_f:.4f} ~ {min_f:.4f}   | {len(rank_pool):<10} | {current_k}")

    print(f"{'-'*60}")
    
    # 5. 保存结果
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(final_dict, f, ensure_ascii=False, indent=4)
        
    print(f"\n✅ Success! Saved {len(final_dict)} stratified words to '{OUTPUT_FILE}'.")
    print(f"   Now go to your 'train_cld.py' and change:")
    print(f'   JSON_DICT_FILE = "{OUTPUT_FILE}"')

if __name__ == "__main__":
    make_stratified_dataset()