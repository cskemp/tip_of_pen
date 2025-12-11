# 1000-Word Prototype: Training Pipeline

## Overview
This folder contains the complete pipeline for generating the 1,000-word dataset and training the prototype neural network. The files are listed in the order of execution.

---

## 1. Data Selection
*Goal: Select 1,000 representative words from the corpus based on frequency.*

### select_stratify_sample.py
Script that ranks all words in the corpus by frequency and performs stratified sampling (dividing into frequency bands) to select 1,000 words.

### stratified_sample_1000.csv
The output CSV file containing the list of 1,000 selected target words and their frequency data.

---

## 2. Dictionary Initialization & Embedding Extraction
*Goal: Build the dictionary structure and populate it with Sound and Meaning vectors.*

### extract_1000_dict.py
Script that reads `stratified_sample_1000.csv` and initializes the Python dictionary structure (keys only, no vectors yet).

### stratified_1000_dict.pkl
Intermediate data file containing the initial empty dictionary structure.

### meaning_embedding_1000.py
Script that loads the empty dictionary and populates it with **Meaning Embeddings** using the RoBERTa model (via offset mapping).

### stratified_1000_dict_meaning.pkl
Intermediate data file containing the dictionary with Meaning vectors.

### pinyin_embedding_1000.py
Script that loads the meaning dictionary and adds **Sound Embeddings** (Pinyin) using the ChineseBERT model.

### stratified_1000_dict_meaningandpinyin.pkl
The fully populated dictionary containing both Meaning (RoBERTa) and Sound (ChineseBERT) vectors for every character in the 1,000-word sample.

---

## 3. Model Training
*Goal: Train the neural network to map inputs to characters.*

### weighted_sample_model.py
The main training script.
* **Input:** `stratified_1000_dict_meaningandpinyin.pkl`
* **Mechanism:** Trains a neural network to map `(Sound + Meaning) -> Character`.
* **Key Feature:** Uses **weighted sampling** during the training loop to simulate "Practice Frequency" (common words are presented more often).
* **Output:** Saves the trained model weights and vocabulary.

### weighted_sample_model.pth
The final saved model artifact.
* Contains: `model_state_dict` (Weights), `char_to_id` (Vocabulary), and `char_freq_map` (True training counts).