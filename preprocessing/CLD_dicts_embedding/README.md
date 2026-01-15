### scrips and files in CLD_dicts_embedding of getting meanning embeddings and pinyin embeddings of all clean_characters in CLD

#### nested dictionaries

`build_word_CLD.dicts.py`: python scrpt of building nested dictionaries of all clean words in CLD, 


`word_centric_dict.json`: nested files, in decending order of word frequency
  "不": {
    "frequency": 18099.3106,
    "characters": [
      {
        "char": "不",
        "pinyin": "bu4",
        "position": 0
      }
    ]
  }

`build_char_index.py`: python script of getting character id, in decending order of weighted character frequency

`char_to_idx.json`: jason file stores the character id

`char_meta.csv`: id and weighted character frequency


#### meaning embedding

`get_meaning_embedding_CLD.py`: getting meaning embedding of all character in nested dictionaries in hfl/chinese-roberta-wwm-ext

`word_meaning_embeddings.pt`: meaning embedding pytorch files
  "不": {
    "frequency": 18099.3106,
    "characters": [
      {
        "char": "不",
        "pinyin": "bu4",
        "position": 0
        "meaning_embedding": Tensor( )
      }
    ]
  }

`check_meaning_embedding.py`: check the structure or meaning embedding pth file, and same character in different context word


#### pinyin embedding

`get_pinyin_embeddings.py`: getting pinyin embedding of all character in nested dictionaries in iioSnail/ChineseBERT-base

`word_pinyin_embddings.pt`: pinyin embedding pytorch files
  "不": {
    "frequency": 18099.3106,
    "characters": [
      {
        "char": "不",
        "pinyin": "bu4",
        "position": 0
        "pinyin_embedding": Tensor( )
      }
    ]
  }


`check_pinyin_embedding_samepinyin.py`: check the structure or pinyin embedding pth file, and same character in different context word



