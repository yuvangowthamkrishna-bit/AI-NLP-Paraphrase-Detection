# AI & NLP – Paraphrase Detection and Semantic Similarity

A natural language processing project exploring traditional machine learning, sentence embeddings and Transformer-based models for paraphrase detection and semantic retrieval.

## Project Overview

The objective of this project is to determine whether two sentences express the same meaning, even when their wording or sentence structure differs.

The project uses the PAWS (Paraphrase Adversaries from Word Scrambling) dataset to investigate the limitations of lexical similarity and the effectiveness of contextual language models.

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Sentence Transformers
- Scikit-learn
- NLTK
- Pandas and NumPy
- Matplotlib
- Jupyter Notebook

## Methodology

### 1. Data Exploration and Text Processing

- Analysed sentence pairs and label distributions.
- Explored unigram, bigram and trigram patterns.
- Compared word frequency and TF-IDF representations.
- Investigated lexical overlap and sentence structure.

### 2. Traditional Machine Learning

- Engineered numerical features from sentence pairs.
- Implemented a Gaussian Naive Bayes classifier.
- Applied stratified five-fold cross-validation.
- Evaluated classification performance and analysed prediction errors.

### 3. Semantic Similarity and Retrieval

- Used Sentence-BERT to generate sentence embeddings.
- Applied cosine similarity to measure semantic relationships.
- Implemented ranked retrieval of candidate paraphrases.
- Evaluated the top five retrieved candidates for selected queries.

### 4. Transformer Fine-Tuning

- Fine-tuned a pretrained DistilBERT model.
- Used 5,000 training sentence pairs.
- Trained for four epochs with a learning rate of 3e-5.
- Evaluated performance on 1,000 test sentence pairs.
- Examined attention weights before and after fine-tuning.

## Model Performance

| Metric | Naive Bayes | Fine-tuned DistilBERT |
|---|---:|---:|
| Accuracy | 56.30% | 63.40% |
| Precision | 48.86% | 58.92% |
| Recall | 24.77% | 50.46% |

The fine-tuned DistilBERT model achieved an F1-score of 0.5436.

Compared with the Naive Bayes baseline, DistilBERT improved test accuracy by 7.10 percentage points and substantially improved recall.

## Key Findings

- Word overlap alone is insufficient for reliable paraphrase detection.
- Higher-order n-grams provide useful information about sentence structure.
- Contextual language models improve classification performance over simple lexical features.
- Semantic retrieval provides an alternative approach to binary paraphrase classification.

## Limitations

The experiments used reduced training and test subsets. Further hyperparameter optimisation, larger training datasets and additional evaluation would be required to establish stronger generalisation.

The implementation is an academic experiment rather than a production-ready NLP system.

## Repository Contents

- Jupyter Notebook containing implementation, analysis and recorded experimental results.
- README containing project documentation.

Reproducing the experiments requires the relevant Python dependencies, dataset access and model downloads.

## Academic Context

Completed as part of COMP3420 – Artificial Intelligence for Text and Vision at Macquarie University in 2026.

## Author

Yuvan Gowtham Krishna

Bachelor of Information Technology – Artificial Intelligence  
Macquarie University
