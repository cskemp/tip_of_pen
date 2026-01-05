### preprocessing file

`simple_dict_of_dicts_embedding`: training how to get the embedding in a nested dictionarie

`100-1000_training`: it's a sample training using just 1000 words from CLD

`CLD`: read CLD database and get all tokens of all characters in CLD, and keep all "clean characters" which exclude the "weird characters"(the hfl/chinese-roberta-wwm-ext can't tokenize) 

`CLD_dicts_embedding`: get nested dicts of all character within a context word, and extract their meaning embeddings and pinyin embedding