---
title: codemix
emoji: ⭕
colorFrom: blue
colorTo: red
sdk: docker
app_port: 8501
pinned: false
short_description: Sentiment analysis for code-mixed Hinglish
---

# Codemix: Hinglish sentiment analyzer

Type Hinglish the way people actually write it — Roman script, Devanagari, or both, with emojis — and get:

- the sentiment (positive / negative / neutral) with confidence and class probabilities
- each word's language (Hindi / English / other) from a char-CNN + BiLSTM tagger, the Code-Mixing Index and writing style
- the text with Hindi words transliterated to Devanagari
- whether MuRIL, TF-IDF and the char BiLSTM agree, and which words the BiLSTM's attention focused on

A second page scores a CSV file (with live accuracy if it has labels) and shows the project's results.

Code and experiments: https://github.com/gogoi-anuraj/code-mix-sentiment-analysis
