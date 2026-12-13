# Within-word tone-context screening

Rule-based CLD screening, not acoustic confirmation. Counts are items, not trials.
Missing words are unresolved, never negative classifications.

```json
{
  "huang": {
    "items": 200,
    "matched": 200,
    "target_half_third_context": 12,
    "target_3_before_neutral_review": 2,
    "word_33": 6,
    "target_neutral_in_CLD": 1,
    "target_33_candidate": 1,
    "target_33_unambiguous_in_CLD": 1
  },
  "wang_small": {
    "items": 200,
    "matched": 200,
    "target_half_third_context": 12,
    "target_3_before_neutral_review": 2,
    "word_33": 6,
    "target_neutral_in_CLD": 1,
    "target_33_candidate": 1,
    "target_33_unambiguous_in_CLD": 1
  },
  "wang_full": {
    "items": 1600,
    "matched": 1592,
    "target_3_before_neutral_review": 12,
    "word_yi_candidate": 5,
    "word_33": 44,
    "target_half_third_context": 105,
    "target_33_candidate": 16,
    "target_33_unambiguous_in_CLD": 14,
    "word_bu_candidate": 2,
    "target_neutral_in_CLD": 16
  }
}
```

## Target 3+3 candidates and unresolved words

| Dataset | Item | Target | Word | CLD pinyin | Target position | Review |
|---|---:|---|---|---|---|---|
| huang | 151 | 侮 | 侮辱 | wu3 ru3 | [1] | matched |
| wang_small | 1239 | 侮 | 侮辱 | wu3 ru3 | [1] | matched |
| wang_full | 17 | 百 | 一百 |  | [] | missing_word |
| wang_full | 35 | 宝 | 宝宝 | bao3 bao3 | [1, 2] | Repeated target; second syllable may be neutral. |
| wang_full | 78 | 鬓 | 两鬓 |  | [] | missing_word |
| wang_full | 98 | 采 | 采取 | cai3 qu3 | [1] | matched |
| wang_full | 229 | 岛 | 岛屿 | dao3 yu3 | [1] | matched |
| wang_full | 353 | 抚 | 抚养 | fu3 yang3 | [1] | matched |
| wang_full | 413 | 拐 | 拐角 | guai3 jiao3 | [1] | matched |
| wang_full | 570 | 减 | 减少 | jian3 shao3 | [1] | matched |
| wang_full | 575 | 剑 | 剑桥 |  | [] | missing_word |
| wang_full | 598 | 脚 | 脚趾 | jiao3 zhi3 | [1] | matched |
| wang_full | 614 | 届 | 本届 |  | [] | missing_word |
| wang_full | 730 | 理 | 理解 | li3 jie3 | [1] | matched |
| wang_full | 763 | 磷 | 白磷 |  | [] | missing_word |
| wang_full | 769 | 领 | 领导 | ling3 dao3 | [1] | matched |
| wang_full | 785 | 卵 | 卵子 | luan3 zi3 | [1] | Suffix 子 may be neutral rather than CLD zi3. |
| wang_full | 792 | 裸 | 裸体 | luo3 ti3 | [1] | matched |
| wang_full | 796 | 两 | 两者 |  | [] | missing_word |
| wang_full | 823 | 每 | 每个 |  | [] | missing_word |
| wang_full | 838 | 秒 | 一秒 |  | [] | missing_word |
| wang_full | 839 | 渺 | 渺小 | miao3 xiao3 | [1] | matched |
| wang_full | 913 | 捧 | 捧场 | peng3 chang3 | [1] | matched |
| wang_full | 1239 | 侮 | 侮辱 | wu3 ru3 | [1] | matched |
| wang_full | 1423 | 勇 | 勇敢 | yong3 gan3 | [1] | matched |
| wang_full | 1613 | 阻 | 阻止 | zu3 zhi3 | [1] | matched |
