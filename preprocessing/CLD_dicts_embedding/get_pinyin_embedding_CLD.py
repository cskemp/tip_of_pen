import json
import torch
import os
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel

# ============================
# 1. 配置
# ============================
INPUT_FILE = 'preprocessing/CLD_dicts_embedding/word_centric_dict.json'  # 你的字典路径
OUTPUT_FILE = 'preprocessing/CLD_dicts_embedding/word_pinyin_embeddings.pt' # 输出文件
MODEL_NAME = "iioSnail/ChineseBERT-base"

# ============================
# 2. 加载资源
# ============================
print("1. Loading Dictionary...")
with open(INPUT_FILE, 'r', encoding='utf-8') as f:
    word_dict = json.load(f)

print("2. Loading ChineseBERT Pinyin Layer...")
# use_fast=False 必须加，否则拿不到 pinyin_dict
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True, use_fast=False)
model = AutoModel.from_pretrained(MODEL_NAME, trust_remote_code=True)
model.eval()

# 提取拼音层 (只用这一层，不需要跑整个 BERT)
pinyin_layer = model.bert.embeddings.pinyin_embeddings

# ============================
# 3. 核心函数 (无缓存)
# ============================
def get_pinyin_vec_fresh(pinyin_str):
    """
    每次调用都重新计算，绝不查表
    """
    if not pinyin_str: return None
    
    # ChineseBERT 固定长度 8
    ids = [0] * 8 
    try:
        # 将拼音字符串转 ID
        for i, char in enumerate(pinyin_str[:8]):
            if char in tokenizer.pinyin_dict["char2idx"]:
                ids[i] = tokenizer.pinyin_dict["char2idx"][char]
    except Exception as e:
        return None

    # 转 Tensor 并过模型
    # Shape: [Batch=1, Seq=1, Pinyin_Len=8]
    tensor_in = torch.tensor([ids], dtype=torch.long).unsqueeze(0)
    
    with torch.no_grad():
        # 这里发生了实际的矩阵运算
        out = pinyin_layer(tensor_in).squeeze()
        
    return out

# ============================
# 4. 主循环 (硬跑)
# ============================
final_data = {}

print("3. Starting Extraction (No Cache Mode)...")
print("   This might take a few minutes on a laptop.")

# 遍历每一个词
for word, data in tqdm(word_dict.items(), desc="Extracting"):
    new_chars = []
    
    # 遍历词里的每一个字
    for char_info in data['characters']:
        p = char_info.get('pinyin')
        vec = None
        
        if p:
            # 【关键】这里不再查 cache，直接调用计算函数
            vec = get_pinyin_vec_fresh(p)
        
        # 存入结果
        # 注意：这里我们只存 pinyin embedding，保留原有结构
        item = char_info.copy()
        if vec is not None:
            item['pinyin_embedding'] = vec
            
        new_chars.append(item)
    
    final_data[word] = {
        "frequency": data['frequency'],
        "characters": new_chars
    }

# ============================
# 5. 保存
# ============================
print(f"4. Saving to {OUTPUT_FILE}...")
torch.save(final_data, OUTPUT_FILE)
print("✅ Done! You can now verify consistency.")

