# Yelp-Sentiment-Analysis
Analyzing Classical Machine Learning vs Deep Learning for Sentiment Analysis

# Classical Machine Learning vs Deep Learning for Sentiment Analysis

A comparative study of classical machine learning and deep learning models for binary sentiment classification on the Yelp review dataset, evaluating whether deep learning methods (LSTM, TinyBERT) consistently outperform simpler models (Logistic Regression, Linear SVM) as training data scales.

## Overview

Sentiment analysis is widely used for product reviewing, social media monitoring, customer satisfaction analysis, and business intelligence. This project runs a systematic, controlled comparison of four models across two dataset sizes to determine whether deep learning's added complexity and computational cost is justified by meaningfully better performance.

Yelp reviews were converted into binary sentiment labels (4 to 5 stars = positive, 1 to 2 stars = negative, 3 star reviews excluded). Two subsets were built for scalability testing: a small dataset of 20,000 reviews and a large dataset of 50,000 reviews.

## Models Evaluated

- **Logistic Regression** (TF-IDF features)
- **Linear SVM** (LinearSVC, TF-IDF features)
- **LSTM** (embedding layer + stacked LSTM layers, TensorFlow/Keras)
- **TinyBERT** (`huawei-noah/TinyBERT_General_4L_312D`, Hugging Face transformers)

## Hypotheses

1. Classical models will match or beat deep learning models on the small dataset (20k reviews).
2. Deep learning models, especially TinyBERT, will outperform classical models on the large dataset (50k reviews) due to richer contextual representations.
3. Deep learning models will require substantially more training time and compute than classical models across both datasets.

## Data & Preprocessing

- Source: Yelp Academic Dataset (`yelp_academic_dataset_review.json`), first 200,000 reviews sampled
- 3 star reviews removed; ratings binarized (4 to 5 stars = 1, 1 to 2 stars = 0)
- Class distribution retained at roughly 80% positive, 20% negative to reflect real world conditions
- 70/15/15 train/validation/test split via scikit-learn
- TF-IDF vectorization with a 5,000 word vocabulary for classical models
- Keras tokenizer (max words = 5,000) for LSTM
- `AutoTokenizer` (pretrained) for TinyBERT
- All sequences padded/truncated to 200 words, covering ~90% of the dataset

## Results

### Logistic Regression

| Metric | Small Dataset | Large Dataset |
|---|---|---|
| Accuracy (%) | 93.90 | 93.51 |
| Precision (%) | 95.92 | 95.90 |
| Recall (%) | 96.37 | 95.85 |
| F1-Score (%) | 96.14 | 95.88 |
| ROC-AUC (%) | 97.17 | 97.46 |
| Training Time (s) | 0.46 | 1.52 |

### Linear SVM

| Metric | Small Dataset | Large Dataset |
|---|---|---|
| Accuracy (%) | 94.47 | 95.07 |
| Precision (%) | 95.99 | 96.54 |
| Recall (%) | 97.04 | 97.23 |
| F1-Score (%) | 96.51 | 96.88 |
| ROC-AUC (%) | 90.95 | 92.14 |
| Training Time (s) | 0.33 | 1.20 |

### LSTM

| Metric | Small Dataset | Large Dataset |
|---|---|---|
| Accuracy (%) | 88.37 | 94.96 |
| Precision (%) | 91.01 | 96.30 |
| Recall (%) | 94.59 | 97.34 |
| F1-Score (%) | 92.77 | 96.82 |
| ROC-AUC (%) | 79.87 | 91.73 |
| Training Time (s) | 470.35 | 1042.87 |

### TinyBERT

| Metric | Small Dataset | Large Dataset |
|---|---|---|
| Accuracy (%) | 93.87 | 95.44 |
| Precision (%) | 94.24 | 97.14 |
| Recall (%) | 98.22 | 97.07 |
| F1-Score (%) | 96.19 | 97.11 |
| ROC-AUC (%) | 98.21 | 98.67 |
| Training Time (s) | 3092.32 | 7752.69 |

## Key Findings

- Logistic Regression and Linear SVM delivered consistently strong, stable performance across both dataset sizes (accuracy 93.51% to 95.07%, F1 95.88% to 96.88%) with training times under 2 seconds, making them highly efficient baselines.
- LSTM was sensitive to dataset size: weak on the small dataset (F1 = 92.77%, ROC-AUC = 79.87%) but improved substantially on the large dataset (F1 = 96.82%, ROC-AUC = 91.73%), at a training cost of 470 to over 1,000 seconds.
- TinyBERT gave the strongest overall deep learning performance, matching classical models on the small dataset (F1 = 96.19%) and achieving the best scores of any model on the large dataset (Accuracy = 95.44%, F1 = 97.11%, ROC-AUC = 98.67%), though with the highest training cost by far (3,092 to 7,753 seconds).
- Classical models remain dependable, low cost baselines; TinyBERT offers the best accuracy when the added compute is acceptable.

## Limitations & Future Work

- TinyBERT was used instead of full BERT/DistilBERT due to hardware constraints; comparing against full scale transformers could clarify how much performance is lost to distillation.
- The binary labeling scheme excluded 3 star reviews; incorporating a neutral class or multi class classification could give a more realistic evaluation.
- Dataset size was capped at 50,000 samples; testing on a larger corpus would help evaluate scaling behavior further.
- TinyBERT was trained for only 2 epochs; additional epochs and fine tuning could improve results further.


## Tools & Libraries

- Python, scikit-learn, TensorFlow/Keras, PyTorch, Hugging Face Transformers




