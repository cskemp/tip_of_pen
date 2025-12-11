import pickle
import os
import numpy as np
file_path = "preprocessing/100-1000_training/stratified_1000_dict_meaningandpinyin.pkl"
print(f"--- 🔍 Inspecting File: {file_path} ---")

if os.path.exists(file_path):
    # 2. Load Data
    try:
        with open(file_path, "rb") as f:
            data_dict = pickle.load(f)
        print("✅ File loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading pickle: {e}")
        exit()

    # 3. Check Top-Level Stats
    print(f"📊 Total Words: {len(data_dict)}")
    print(f"   Data Type:   {type(data_dict)}")
    
    # 4. Deep Inspection (First 3 Words)
    print("\n--- 🧬 Structure Sample (First 3 Words) ---")
    
    count = 0
    for word in data_dict:
        if count >= 3: break
        
        print(f"📂 Word: {word}")
        char_dict = data_dict[word]
        
        if not isinstance(char_dict, dict):
            print(f"   ❌ Error: Value is not a dictionary! Found {type(char_dict)}")
            continue

        for char in char_dict:
            info = char_dict[char]
            
            # A. Check Pinyin
            pinyin = info.get('pinyin', 'MISSING')
            
            # B. Check Meaning Embedding
            if 'meaning_embedding' in info:
                m_emb = info['meaning_embedding']
                if isinstance(m_emb, np.ndarray) and m_emb.shape == (768,):
                    m_status = "✅ Meaning (768,)"
                else:
                    m_status = f"⚠️ Meaning Bad Shape: {type(m_emb)} {getattr(m_emb, 'shape', '')}"
            else:
                m_status = "❌ Meaning MISSING"

            # C. Check Pinyin Embedding
            if 'pinyin_embedding' in info:
                p_emb = info['pinyin_embedding']
                if isinstance(p_emb, np.ndarray) and p_emb.shape == (768,):
                    p_status = "✅ Sound (768,)"
                else:
                    p_status = f"⚠️ Sound Bad Shape: {type(p_emb)} {getattr(p_emb, 'shape', '')}"
            else:
                p_status = "❌ Sound MISSING"
            
            # Print Report Row
            print(f"   └── Char: '{char}' | Pinyin: {pinyin} | {m_status} | {p_status}")
        
        count += 1
        print("-" * 30)

    print("\n✅ Inspection Complete.")

else:
    print(f"❌ Error: File not found at {file_path}")
    print("Please check the folder name and filename spelling.")