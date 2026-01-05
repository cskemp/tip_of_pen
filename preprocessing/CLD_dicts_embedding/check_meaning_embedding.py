import torch

# 1. 加载文件
# map_location='cpu' 保证即使你在其他设备上生成的，也能在当前电脑打开
PATH = 'preprocessing/CLD_dicts_embedding/word_meaning_embeddings.pt'
print(f"📂 Loading {PATH} ...")
data = torch.load(PATH, map_location='cpu')

print(f"✅ Loaded successfully! Total words: {len(data)}")
print("-" * 50)

# ==========================================
# 🔍 检查 1：随便看一个词的内部结构
# ==========================================
sample_word = "自然"
if sample_word in data:
    print(f"🧐 Inspecting word: 【{sample_word}】")
    word_info = data[sample_word]
    
    # 打印频率
    print(f"   Frequency: {word_info['frequency']}")
    
    # 打印每个字的信息
    for char_info in word_info['characters']:
        char = char_info['char']
        pinyin = char_info.get('pinyin')
        vec = char_info.get('meaning_embedding')
        
        # 检查向量是否存在，以及形状
        vec_status = f"Tensor shape: {vec.shape}" if vec is not None else "None"
        print(f"   └── Char: '{char}' | Pinyin: {pinyin} | {vec_status}")
        
        # 如果你想看具体的数字（前5位），取消下面这行的注释
        # print(f"       First 5 values: {vec[:5]}")

else:
    print(f"Word {sample_word} not found.")

print("-" * 50)

# ==========================================
# 🧪 检查 2：验证实验 (Consistency Check)
# ==========================================
print("🧪 Experiment: Verifying if identical characters in different words have different vectors...")

# 我们对比 "自然" 的 "自" (zi4) 和 "自己" 的 "自" (zi4)
word_a = "自然"
word_b = "自己"

if word_a in data and word_b in data:
    # 提取 "自" 的向量 (假设都在第一个位置)
    vec_a = data[word_a]['characters'][0]['meaning_embedding'] # 自(zi4)
    vec_b = data[word_b]['characters'][0]['meaning_embedding'] # 自(zi4)
    
    # 验证是否相等
    is_same = torch.equal(vec_a, vec_b)
    
    print(f"   Vec A source: {word_a} -> {data[word_a]['characters'][0]['pinyin']}")
    print(f"   Vec B source: {word_b} -> {data[word_b]['characters'][0]['pinyin']}")
    
    if is_same:
        print("   ❌ RESULT: Something went wrong")
    else:
        print("   ✅ RESULT: They should be different")
else:
    print("   ⚠️ Skipped: Words for verification not found.")

print("-" * 50)