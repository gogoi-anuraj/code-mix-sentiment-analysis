# BhashaMix: Hinglish Sentiment Analyzer

Sentiment analysis for code-mixed Hindi-English text, using LSTMs and transformers.

BhashaMix classifies Hinglish social-media text as positive, negative or neutral, whether it is typed in Roman script, Devanagari or a mix. It also tests whether converting Hindi words to Devanagari before classification helps.

## Status

- [x] Part 0: setup
- [ ] Part 1: data loading and EDA
- [ ] Part 2: preprocessing
- [ ] Part 3: baselines
- [ ] Part 4: LSTM ladder
- [ ] Part 5: token tagger
- [ ] Part 6: transliteration pipeline
- [ ] Part 7: MuRIL
- [ ] Part 8: experiments
- [ ] Part 9: app and deployment
- [ ] Part 10: write-up

## Repository layout

```
configs/config.yaml   all settings and hyperparameters
src/                  reusable code (utils, preprocessing, models, training)
notebooks/            one notebook per part, run on Kaggle
tests/                unit tests (run with: pytest -q)
data/, models/        local only, not committed
results/              results_log.csv and figures
```

## Running on Kaggle

1. New notebook, Settings: Accelerator = GPU, Internet = On.
2. Import `notebooks/00_setup_check.ipynb`, set `GITHUB_USER`, Run All.

## Credits

Transliteration uses AI4Bharat's IndicXlit model, via a CTranslate2 conversion.
Sentiment data: SemEval-2020 Task 9 (SentiMix) Hinglish corpus.
