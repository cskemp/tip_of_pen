# folder of "mini_CLD_1000words"

This directory contains a subset of 1,000 words selected from the original CLD corpus. It serves as a pilot test (mini-test) to validate the efficacy of the model training pipeline before scaling up to the full corpus.

## make_mini_dataset.py
The script used to generate this mini-dataset. It employs stratified sampling to ensure a balanced distribution of word frequencies: the original CLD corpus was divided into 10 frequency ranks, and 100 words were randomly sampled from each rank.


## mini_1000_dict.json
The dataset file containing the 1,000 extracted words. It is stored as a nested dictionary (JSON format), including metadata for each entry such as word frequency, constituent characters, and Pinyin.


## training_pipeline_1000words.py
The main execution script for the training pipeline. It handles data loading, model initialization, and the training loop for the 1,000-word dataset.


## mp2cnet_1000words.pth （meaning pinyin to character network）
(MP2CNet: Meaning & Pinyin to Character Network) The model checkpoint file containing the trained weights and state dictionary after the training pipeline has completed.


## training_log.md
A record of the training process, documenting the model's output, loss convergence, and other relevant logs generated during execution.


## char_to_id.json
The vocabulary mapping file that links each unique character to a specific integer ID.
- Note: This mapping is generated based on the logic sorted(self.unique_chars), ensuring characters are sorted deterministically (e.g., by Unicode value). This file is crucial for ensuring consistency between the training phase and subsequent evaluation steps.