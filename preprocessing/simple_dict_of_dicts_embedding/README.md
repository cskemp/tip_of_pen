## Contextual Embedding Generation Pipeline

This folder contains scripts and data used to generate multimodal (meaning and pinyin) embeddings for Chinese characters based on their word context.

## File structure

### extract_simple10_dict_of_dicts.py

Script that reads corpus from `rawdata/rawdata/chineselexicaldatabase2.1.txt` and initializes the dictionary structure (drawers) for 10 sample words.

### simple10_dict.pkl

Intermediate data file containing the initial dictionary structure (keys only, no vectors).

### meaning_embedding_offset.py

Script that loads the initial dictionary (`simple10_dict.pkl`) and populates it with meaning embeddings using the RoBERTa model using offset_mapping. The script includes a validation step to check the cosine similiarity between identical characters in different context word.

### simple10_dict_meaning.pkl

Data file containing the dictionary populated with meaning embeddings.

### pinyin_embedding.py

Script that loads the initial dictionary (`simple10_dict.pkl`), extracts in-context pinyin embeddings using the ChineseBERT model (utilizing the correct pinyin from the dictionary). The script saves the final result to simple10_dict_pinyin.pkl and includes a validation step to check the cosine similarity between identical characters with different pinyin pronunciations in different contexts.

### simple10_dict_pinyin.pkl

Data file containing the dictionary populated with in-context pinyin embeddings.

### get_tokens_CLD.py

get all tokens of words in CLD (tokens_CLD_all.csv) and filter out [UNK] (tokens_CLD_clean.csv), and save them in "preporcessing" .
