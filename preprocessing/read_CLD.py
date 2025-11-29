import pandas as pd

# 1. Load the database
# We use 'header=0' because the first row contains column names (Word, C1, C2...)
# We use encoding='utf-8' because it contains Chinese characters
file_path = 'rawdata/chineselexicaldatabase2.1.txt' 

try:
    df = pd.read_csv(file_path, encoding='utf-8')
    print("✅ File loaded successfully!")
except UnicodeDecodeError:
    # Sometimes Windows files need 'gbk' or 'utf-16'. If the above fails, try this:
    print("⚠️ UTF-8 failed, trying GBK encoding...")
    df = pd.read_csv(file_path, encoding='gbk')

output_filename = 'rawdata/chineselexicaldatabase2.1.csv'

df.to_csv(output_filename, index=False, encoding='utf-8-sig')