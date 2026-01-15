### stage 1 or stage 2

in my training model, i input the meaning embedding and pinyin embedding of the target character, is that means it's already retrieved the semantic and phonological information? If so, in terms of the two stages model in language production, which means people retrieve the semantic or the concept of character or word first, and the extract their sub-lexical information(depending on the task demand, if speaking taks it's phonology, if writing task, it's orthography). 
So how to explain, if a given meaning embedding and pinyin embedding means successfully retrieval of Stage1 (smeantic-lexical stage, the models also mistake some characters.

提出理论悖论 -> 构建计算模型 -> 模拟人类行为数据 -> 模拟神经损伤/生理数据 -> 提出统一解释


### 字形产生中，音和形之间的权重
if meaning + pinyin -> character，那么meaning和pinyin分别的权重是什么？这个权重是否会因为什么条件而发生改变吗？
#### 音形义的干扰效果
- 同音字干扰假设
- 同义字干扰假设
- 形近字干扰假设
- 使用embedding量化所有汉字间的相似性，包括音、形、义
    - 做RSA：将每个character的softmax distribution和音形义相似性的系数，进行相关性比较，还可以画出他们的分布图，看看distribution和哪个相似性的图是比较吻合的

### TOP的本质是什么？
- threshold：ROC曲线

### 模型中隐藏层的特征向量H
- 对隐藏层H进行聚类分析？
- t-SNE画出每次prediction，隐藏向量和其他向量的距离

### 汉字表征的储存，还是，汉字表征的传递过程？