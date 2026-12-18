# CodeMix: Hinglish Sentiment Analyzer

Sentiment analysis for code-mixed Hindi-English text as people actually type it — Roman script, Devanagari or both, with emojis — and a controlled experiment on whether **transliterating Hindi words to Devanagari** helps LSTMs and transformers.

**Live demo:** https://code-mix-sentiment-analysis.streamlit.app &nbsp;·&nbsp; **Models:** [huggingface.co/gogoi-anuraj/code_mix_repo](https://huggingface.co/gogoi-anuraj/code_mix_repo)

![Analyzer: sentiment and class probabilities](docs/images/app_analyzer.png)

## Results at a glance

Macro-F1 (%) on SentiMix Hinglish, text as typed. LSTMs and MuRIL: mean ± std over 3 seeds.

| Model | Validation | Test | Size | CPU ms / sentence |
|---|---|---|---|---|
| Majority class | 18.2 | – | – | – |
| TF-IDF + Logistic Regression | 61.99 | 69.13 | | |
| TF-IDF + linear SVM | 62.81 | 69.17 | 2.7 MB | 1.8 |
| LSTM | 60.09 ± 0.41 | 64.91 | | |
| BiLSTM | 59.75 | 63.49 | | |
| BiLSTM + attention | 60.40 | 64.78 | | |
| Char-CNN + BiLSTM + attention | 60.45 ± 0.66 | 66.39 ± 0.53 | 6.4 MB | 5.3 |
| **MuRIL** (fine-tuned) | **64.89 ± 0.39** | **70.96 ± 0.34** | 912 MB | 83 |

**Key findings**

1. **Pretraining is what the small models lack.** Fine-tuned MuRIL beats TF-IDF by **+2.25 test Macro-F1** (paired bootstrap 95% CI [+0.7, +3.7], p = 0.003). No LSTM beat a well-tuned TF-IDF — not even a character-aware one built for spelling variants.
2. **Transliteration barely helps on its own.** Converting Hindi words to Devanagari changed scores by **0 to +1.5 points depending on the split** (significant on test for the word LSTM and MuRIL, not on validation). It shrank the vocabulary by only 3%: variant spellings often map to different Devanagari spellings too.
3. **Its clearest value is reading Devanagari.** Trained on transliterated tweets, MuRIL told positive from negative **Devanagari product reviews at ~73 Macro-F1 without ever training on Devanagari text**; models trained on Roman text alone were at chance.
4. **Better word tags would not help.** Using the dataset's gold language tags instead of my tagger's never improved sentiment — the tagger is consistent where human tags are not.
5. **Dropped vowels hurt most.** *bahut → bht* cost every model 3–6 points; MuRIL was the most robust overall.

## What the app shows

Type a sentence (Roman, Devanagari or mixed) and get:

| Output | How it is computed |
|---|---|
| Sentiment, confidence, class probabilities | MuRIL (default), TF-IDF or the char BiLSTM |
| "Low confidence" note | below the confidence where the model was right < 50% of the time on validation |
| Each word's language: Hindi / English / Other | char-CNN + BiLSTM token tagger (Part 5) |
| Code-Mixing Index and writing style | from the word tags and Unicode script ranges |
| Normalized text | Hindi-tagged words transliterated with IndicXlit + word-frequency re-ranking |
| Do the models agree? | MuRIL, TF-IDF and the BiLSTM on both inputs, flagged when they differ |
| Word importance | BiLSTM attention weights |
| Latency | per stage |

A second page scores a CSV (with live Macro-F1, per-class precision/recall and a confusion matrix when it has labels) and shows the project's results.

![Word languages, Code-Mixing Index and normalized text](docs/images/app_languages.png)

![Batch scoring a CSV file](docs/images/app_batch.png)

## How it works

```mermaid
flowchart LR
    T["Tweet<br/>movie ekdum bakwas thi yaar 😤"] --> C[Clean<br/>@user, URLs, repeated letters]
    C --> G[Token tagger<br/>Hin / Eng / Other]
    G --> X[Transliterate Hindi words<br/>IndicXlit + re-ranking]
    C -- "A: as typed" --> M[Sentiment model]
    X -- "B: Hindi in Devanagari" --> M
    M --> S[Positive / Neutral / Negative]
```

- **A** reads the text as typed, **B** reads it with Hindi words in Devanagari, **C** averages the A and B models' probabilities.
- The same pipeline gives the app its word tags, Code-Mixing Index, writing style and normalized text.

## Data

[SentiMix Hinglish](https://ritual-uh.github.io/sentimix2020/) (SemEval-2020 Task 9, [Zenodo](https://zenodo.org/records/3974927), CC BY 4.0): tweets labelled positive, negative or neutral, with every word tagged Hindi, English or Other.

- **Splits:** 13,961 train / 3,000 validation / 3,000 test, after removing 3 duplicate or leaked training tweets and 36 noisy ones. The test file's mis-decoded characters were repaired with `ftfy`.
- **Preprocessing (all models):** `<user>` / `<url>` placeholders, repeated letters capped at two, Roman text lowercased, Devanagari untouched; MuRIL sees emojis as words.
- **Evaluation:** Macro-F1 with bootstrap 95% confidence intervals; a separate score on "novel" tweets with no near-copy in training (~92% of validation and test); every run in [`results/results_log.csv`](results/results_log.csv).
- **Zero-shot check:** [IndicSentiment](https://huggingface.co/datasets/ai4bharat/IndicSentiment) Hindi, 1,152 Devanagari product reviews (positive / negative only), never used for training.

## Experiments in detail

### 1. Model ladder
Each step adds one idea: no word order (TF-IDF) → sequence (LSTM) → both directions (BiLSTM) → attention → characters (char-CNN) → pretraining (MuRIL).

![Model comparison on validation](results/figures/part7_all_models_val.png)

- TF-IDF's character n-grams already handle much of the spelling variation; the LSTMs overfit from epoch 2.
- A tuned word-level BiLSTM scored *lower* on fresh seeds than its tuning run suggested (the winner's curse of a one-seed sweep); the char-aware model is the best LSTM.
- Paired bootstrap on test: MuRIL vs TF-IDF SVM **+2.25** (p = 0.003), MuRIL vs char BiLSTM **+4.36** (p < 0.001), TF-IDF vs char BiLSTM **+2.11** (p = 0.003).
- Every model scores ~6 points higher on test than on validation. Near-duplicates, class balance and tweet length do not explain it; the test set appears to be easier.

### 2. Transliteration: A vs B vs C
Change in Macro-F1 against A, paired bootstrap 95% CI (mean over seeds):

| Model | B − A (val) | B − A (test) | C − A (val) | C − A (test) |
|---|---|---|---|---|
| TF-IDF + LogReg | +0.07 [−1.0, +1.1] | −0.03 | +0.53 [−0.2, +1.3] | +0.73 [+0.0, +1.5] |
| Word BiLSTM + attn | +0.35 [−0.7, +1.3] | **+1.47** [+0.4, +2.5] | **+1.25** [+0.6, +1.9] | **+2.18** [+1.5, +2.9] |
| Char BiLSTM + attn | +0.40 [−0.5, +1.4] | −0.28 | **+1.28** [+0.6, +2.0] | **+1.30** [+0.6, +2.0] |
| MuRIL | −0.25 [−1.3, +0.8] | **+1.14** [+0.1, +2.2] | +0.60 [−0.0, +1.3] | **+1.63** [+0.9, +2.3] |

![Transliteration experiment](results/figures/part8a_transliteration.png)

- **Is C just ensembling?** Averaging two A models with different seeds gives the same gain on validation. On test, B adds ~1 point beyond plain averaging for MuRIL (+1.23 [+0.6, +1.9]) and the word BiLSTM (+0.88 [+0.2, +1.5]).
- **Hypotheses from the plan:** "the word LSTM gains most" — weakly supported (test only). "MuRIL gains less" — not supported.
- **Gold tags (oracle):** B with the dataset's gold word tags was never better than B with my tagger (word BiLSTM on test: −1.14 [−2.0, −0.2]).

### 3. Devanagari zero-shot (IndicSentiment Hindi)
Reviews are only positive or negative, but the models (trained with a neutral class) answered neutral for 58–100% of them, so 3-class Macro-F1 sits at or below the 33.5 majority baseline for every model. Asking only "positive or negative?" (chance = 50):

| Model | Trained on A | Trained on B |
|---|---|---|
| TF-IDF + LogReg | 33.5 | 57.8 |
| Word BiLSTM + attn | 35.6 | 56.4 |
| Char BiLSTM + attn | 34.1 | 56.0 |
| MuRIL | 61.3 ± 12.9 | **72.8 ± 8.4** |

A Roman-only vocabulary covers 22% of the review tokens; with B it covers 67%. Two shifts at once (tweets → reviews, Roman → Devanagari), so treat these as a rough signal.

### 4. Robustness
Change in test Macro-F1 when test tweets are perturbed before cleaning (single runs):

| Perturbation | TF-IDF + SVM | Char BiLSTM | MuRIL |
|---|---|---|---|
| Emojis removed | −0.2 | −0.3 | +0.1 |
| Punctuation removed | −0.1 | −0.5 | −0.4 |
| Letters repeated (*bahut → bahuuuut*) | −0.4 | −5.0 | −1.6 |
| Random typos | −0.9 | −3.0 | −0.4 |
| Vowels dropped (*bahut → bht*) | −3.4 | −5.8 | −2.8 |

![Robustness](results/figures/part8b_robustness.png)

### 5. Efficiency and calibration
- On CPU, one sentence takes 1.8 ms (TF-IDF), 5.3 ms (char BiLSTM) or 83 ms (MuRIL). The tagger adds 1.2 ms; transliteration adds ~175 ms for unseen words and ~0.02 ms once they are cached.
- The app loads MuRIL in bfloat16 (906 → 453 MB): same prediction on 1,000 of 1,000 validation tweets, largest probability change 0.014.
- MuRIL's confidence is fairly honest (test ECE 0.053). Temperature scaling fitted on validation made it *worse* (0.063): MuRIL is under-confident on the easier test set, so a correction learned on validation does not transfer.
- Averaging MuRIL with TF-IDF (weight tuned on validation) added +0.30 on test (p = 0.08): not worth a second model.

### 6. Supporting components
- **Token tagger** (char-CNN + BiLSTM): 89.9 ± 0.1% accuracy on Roman-script words, vs 83.8% for a dictionary lookup and 85.2% for character n-gram logistic regression; 6.2 MB, 0.8–1.2 ms per tweet.
- **Transliteration:** IndicXlit (CTranslate2 conversion) with Hindi word-frequency re-ranking: top-1 accuracy 49.4 → **54.6%** on Aksharantar Hindi (top-10 83.9%), and, after keeping unknown short words in Roman script, 90.8% of transliterated SentiMix words are real Hindi words (from 80.8%).

## Error analysis

- **Neutral is the model's fallback.** 93–95% of all errors involve the neutral class. On 30 hand-written sentences (my own labels), MuRIL got every positive and neutral one right but called 9 of 11 negative ones neutral.
- **One strong word is not enough.** *"movie ekdum bakwas thi yaar 😤"* comes out neutral (65%). Likely causes: a single negative word in an otherwise neutral sentence, and 😤 becoming "face with steam from nose", an emoji also used for pride.
- **Label noise.** Near-identical tweets carry different labels (81–87% of greeting tweets are positive, the rest are not), which caps every model.
- **Transliteration slips** propagate: *ekdum → एकदुम*, *match* (tagged Hindi) → मैच.

## Reproduce

Every part is a Kaggle notebook (free T4 GPU) that clones this repo and rebuilds what it needs:

| Notebook | Part |
|---|---|
| `00_setup_check` | environment and transliteration check |
| `01_data_and_eda` | download SentiMix, EDA |
| `02_preprocessing` | cleaning |
| `03_baselines` | TF-IDF + LR / SVM |
| `04_lstm_ladder`, `04b_lstm_rematch` | LSTM, BiLSTM, attention; char-aware rematch |
| `05_token_tagger` | Hindi / English / Other tagger |
| `06_transliteration` | IndicXlit + re-ranking |
| `07_muril` | MuRIL fine-tuning and calibration |
| `08a_transliteration_experiment` | approaches A / B / C, oracle, zero-shot |
| `08b_robustness_and_efficiency` | significance, fusion, robustness, efficiency |
| `09_app_and_deploy` | app models, Hub upload, deployment |

Settings live in [`configs/config.yaml`](configs/config.yaml); unit tests run with `pytest -q`.

### Run the app locally (Python 3.13)

```bash
pip install -r app/requirements.txt
streamlit run app/app.py        # downloads ~1 GB of models from the Hub on first start
```

## Repository layout

```
app/                  Streamlit app (Analyzer, Batch and results)
configs/config.yaml   all settings and hyperparameters
src/                  data, preprocessing, models, training, evaluation, app pipeline
notebooks/            one Kaggle notebook per part
tests/                unit tests
results/              results_log.csv, predictions, figures
deploy/               optional Hugging Face Docker Space setup
```

## Limitations and future work

- One dataset of tweets; the test set is easier than validation, and labels are noisy around neutral.
- Experiment 5 mixes two shifts (domain and script) and uses translated reviews.
- Not tried: class weights to reduce the neutral fallback, sarcasm, more Hinglish training data, a CRF on the tagger, XLM-R as a second transformer, other Indian languages.

## Credits

- Data: SemEval-2020 Task 9 SentiMix (Patwa et al., 2020), CC BY 4.0; IndicSentiment and Aksharantar by AI4Bharat.
- Models: [MuRIL](https://huggingface.co/google/muril-base-cased) by Google; IndicXlit by AI4Bharat, via a CTranslate2 conversion.
- For context, the best Hinglish system in the SemEval-2020 competition reached 75.0 F1 ([overview paper](https://arxiv.org/abs/2008.04277)); its setup differs from this project's.
