
## Model Training
*Goal: Train the neural network to map inputs to characters.*

### weighted_sample_model.py
The main training script.
* **Input:** `stratified_1000_dict_meaningandpinyin.pkl`
* **Mechanism:** Trains a neural network to map `(Sound + Meaning) -> Character`.
* **Key Feature:** Uses **weighted sampling** during the training loop to simulate "Practice Frequency" (common words are presented more often).
* **Output:** Saves the trained model weights and vocabulary.

### weighted_sample_model.pth (before smoothing freuqnecy and increasing epoches)
The final saved model artifact.
* Contains: `model_state_dict` (Weights), `char_to_id` (Vocabulary), and `char_freq_map` (True training counts).

### weighted_sample_model_run1.pth (after smoothing frequency and increasing epoches)
contain 3 random runs


### frequency_assumption
I calculated the Entropy of the output distribution for each character to verify if practice leads to certainty.

### interference_assumption
I examined the model's Top 2 Predictions to look for signs of interference. I investigated the interference effect by observing the predictions via two routes: the Top 1 Guess in incorrect trials, and the Runner-up (2nd Guess) in correct trials. 