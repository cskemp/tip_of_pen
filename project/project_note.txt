# language production computational model
## Levelt (1989) : conceptual, serial model
1. Conceptualizer (lemma selection: meaning --> word)
2. Formulator (phonological encoding: word --> sound)
3. Articulator

## Dell's model 1999: interactive activation model
1. cascading: Activation flows forward continuously from meaning → lexical → phonological, before a stage has “finished.”
2. feedback: Activation also flows back (e.g., phonology ↔ lexical), so later levels can boost or confuse earlier ones.

### aphasia model (1999)
- aiming to: Explain ==patient error patterns== by changing the network structure (damaged/weakened connections or nodes).
- failure: weights/units/links are impaired, the target rarely wins—more omissions, wrong selections, and longer delays even with the same noise.

### phonological error model (1999)
- aiming to: Explain healthy speakers’ slips under normal noise and competition.
- failure: Noise + similar competitors → the target doesn’t dominate (temporary failure) or a neighbor gets selected (error). Delays = harder competition.

## WEAVER++ (1999) (word-form encoding activation and verification) 
- serial, dicrete: An ordered, rule-based process (concept → lemma → morpho-phonology). Stages use thresholds/verification.
- failure: A stage doesn’t reach threshold (or gets blocked by control/competition rules), so retrieval stops at that stage (e.g., lemma OK, sound encoding fails).
- citation: https://www.ardiroelofsscience.nl/weaver++.htm

###  WEAVER++/ARC model (2022) (WEAVERþþ Arcuate Repetition and Conversatio)
- assumption: Keep WEAVER++’s structure but add continuous time: items race to a decision threshold with parameters for growth rate, competition, and noise. Can fit RT distributions and align with EEG timing, not just averages.
- failure: The target doesn’t hit threshold in time (or a competitor hits first). Higher noise/stronger competitors/slower growth ⇒ more failures and longer RTs.
- citation: https://www.ardiroelofsscience.nl/Roelofs_Cortex_2014.pdf


---


# memory recall computational model
## SAM (1981) (Search of associative memory)
- Assumption: Memory is a network of connections between items and their cues. Remembering means sampling items based on those connection strengths.
- Failure: You either don’t sample the target (the link is too weak) or can’t recover it once sampled (noise or confusion).
- citation: https://psycnet.apa.org/record/1981-20491-001

## MINERVA 2 (Hintzman, 1984)
- Assumption: Every experience leaves a separate trace that stores item features and its context. When you try to recall, all traces together create an echo that represents your memory of it.
- Failure: The echo for the target is too weak or blurred because similar traces interfere — you get nothing or a wrong answer.
- citation: https://link.springer.com/article/10.3758/BF03202365, https://www.sciencedirect.com/science/article/abs/pii/S0749596X20300656, 

## REM (1997) (Retrieving Effectively from Memory)
- Assumption: Memory traces contain noisy features, and recall/recognition is a probabilistic match — like checking which trace is most likely given the cue.
- Failure: The target’s likelihood evidence is too low, or a competitor’s is higher → you fail or mis-recall.
- citation: https://link.springer.com/article/10.3758/BF03209391

## ARC-REM (2001) (assessment of retrieval completion + REM)
- Assumption: Combines REM’s memory strength with a time-based process — evidence accumulates or items are searched until a threshold is reached. Explains both accuracy and RTs.
- Failure: The target’s evidence doesn’t reach threshold in time, or another item hits threshold first → timeout or wrong recall.
- citation: https://pubmed.ncbi.nlm.nih.gov/11294441/

## TCM (2002) / CMR (2009)（Temporal Context / Context-Maintenance-and-Retrieval)
- Assumption: Memory includes a context that slowly changes over time; each item is bound to the context when it was learned. Recall means re-creating that context to cue the next item.
- Failure: The current context is a poor match to the target’s stored context, so the target never gets activated — you “can’t find the right mental time or place.”
- citation:  TCM: https://psycnet.apa.org/record/2002-17325-002, CMR: https://psycnet.apa.org/record/2009-00258-003

Conclusion: Over time, memory models evolved from connection strength (SAM) → multiple traces (MINERVA, REM) → time-based retrieval processes (ARC-REM) → dynamic contextual states (TCM/CMR).
All of them see recall failure as a result of weak evidence, noise, or context mismatch.


---


# Chinese sound(pinyin) embedding model
- Chinese sound = initial + final + tone -> syllable
- Goal: represent phonological similarity among characters

## ChineseBERT - pinyin (2021)
- ChineseBERT: Adds pinyin embeddings (for sound), glyph embeddings (for form), and char embeddings (for meaning) from "BERT-Base, Chinese"
- These are merged in a fusion layer → one unified “fusion embedding”
- citation: https://aclanthology.org/2021.acl-long.161.pdf, http://sias.zju.edu.cn/siasen/2021/1029/c61522a2436753/page.htm
- github: https://github.com/ShannonAI/ChineseBert?tab=readme-ov-file#Download
- A recent follow-up study, **SCCM (2025)** (*Syllable-Character Collaborative Model*), used this pinyin embedding component to train a **speech recognition model**,  
  demonstrating that this embedding effectively captures fine-grained phonological information and can generalize to real speech tasks.


---


# Chinese meaning embedding model
## Word2Vecv (2013)
- A static embedding model trained from word co-occurrence.
- Each word/character has one fixed vector; context-insensitive.
- Simple and interpretable; good for baseline semantic similarity.

## BERT-Base, Chinese (2018)
- Contextual embedding model: meaning changes with sentence context.
- 12 layers, 768 hidden units, 12 heads, ~110M parameters.
- Captures fine-grained semantic activation across contexts.- github: https://github.com/google-research/bert/tree/master


## Chinese-BERT-wwm (2019) (whole-word-masking)
- Improved BERT for Chinese by masking **entire words** (not single characters) during pretraining.
- Makes the model more sensitive to Chinese word-level semantics.
- github: https://github.com/ymcui/Chinese-BERT-wwm

## Chinese RoBERTa-wwm (2020) (Upgraded version of Chinese-BERT-wwm using the RoBERTa framework.)
- Trained on larger Chinese corpora with longer steps, removing the NSP task.
- Produces stronger contextual embeddings for Chinese semantic processing.
- github: https://github.com/ymcui/Chinese-BERT-wwm

Conclusion: 
- Other models such as MiniRBT, LERT, and PERT mainly focus on task efficiency or linguistic fine-tuning rather than character-level semantic similarity.
- For our TOP modeling, Chinese RoBERTa-wwm-ext remains the best choice for contextual semantic embeddings, because it captures how the context word (‘完成’) dynamically influences the target character (‘完’).”


--


# Chinese form embedding model (still searching!! -2025.11.10)

## Glyce (2019) Glyph-vectors for Chinese Character Representations 
- github: https://github.com/ShannonAI/glyce

## ChineseBERT - glyph (2021)

