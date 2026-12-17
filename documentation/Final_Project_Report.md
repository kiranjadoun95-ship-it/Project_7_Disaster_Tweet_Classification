
# NLP Project for Disaster Tweet Classification

## 1. Project Overview
The Disaster Tweet Classification project aims to develop a Natural Language Processing (NLP) and Machine Learning system that identifies whether a tweet is related to a real disaster or not.

Social media platforms such as Twitter are widely used to share information during emergencies. However, not every tweet containing disaster-related words actually describes a disaster. For example, words such as "fire" and "flood" may be used in both real and non-disaster contexts.

The main objective of this project is to build a text classification model that can understand tweet content and classify it into two categories:

- **0 – Not Disaster Related:** The tweet does not describe a real disaster.
- **1 – Disaster Related:** The tweet describes a real disaster.

The project follows a complete machine learning workflow, including data exploration, text preprocessing, feature engineering, model training, evaluation, and deployment through a Flask web application.

A Logistic Regression model using TF-IDF text features was selected after comparing multiple candidate models. The final trained model was saved using Python Pickle and integrated into a Flask web application, where users can enter a tweet and receive its predicted class along with the disaster probability.

This project demonstrates how NLP and machine learning can help classify social media messages and support disaster-related information analysis.


## 2. Problem Statement

The large amount of information shared on social media during emergencies makes it difficult to identify tweets that describe real disasters. Many tweets contain words such as "fire", "flood", "earthquake", or "crash", but these words may also be used in ordinary conversations or figurative expressions.

The main problem is to automatically distinguish between tweets that are genuinely related to disasters and tweets that are not related to real disasters.

Manual identification of such tweets can be time-consuming and challenging when dealing with large amounts of text. Therefore, this project focuses on developing a Natural Language Processing and Machine Learning-based classification system.

The system uses tweet text as input and predicts one of the following classes:

- **0 – Not Disaster Related**
- **1 – Disaster Related**

The challenge is to identify the actual context and meaning of the tweet rather than relying only on individual keywords. The project addresses this problem by applying text preprocessing, TF-IDF feature extraction, model training, and evaluation to develop a disaster tweet classification system.


## 3. Project Objectives

The main objectives of the Disaster Tweet Classification project are:

1. **Dataset Understanding:** To explore and understand the structure, columns, data types, and distribution of the disaster tweet dataset.

2. **Data Cleaning and Preprocessing:** To clean tweet text by handling URLs, HTML entities, user mentions, hashtag symbols, Unicode characters, and unnecessary whitespace while preserving meaningful text information.

3. **Exploratory Data Analysis:** To analyze the distribution of disaster and non-disaster tweets, missing values, duplicate records, tweet lengths, and frequently occurring words.

4. **Feature Engineering:** To extract meaningful text features using Bag of Words (BoW), TF-IDF, tweet metadata, sentiment analysis, and Word2Vec embeddings.

5. **Model Development:** To train and compare different machine learning and deep learning models for disaster tweet classification.

6. **Model Evaluation:** To evaluate model performance using accuracy, precision, recall, F1-score, confusion matrix, ROC-AUC, and Average Precision score.

7. **Model Selection and Optimization:** To select a suitable classification model and improve its performance through hyperparameter tuning and threshold selection.

8. **Web Application Development:** To integrate the saved classification model into a Flask web application that allows users to enter tweet text and receive predictions.

9. **Result Interpretation:** To analyze the model's predictions, identify classification errors, and discuss the limitations of the developed system.

## 4. Dataset Description

The dataset used in this project contains tweets labelled as either disaster-related or non-disaster-related. It is used to train and evaluate a machine learning classification model.

The dataset was provided for the Disaster Tweet Classification task and is stored in the project's raw data folder.

**Dataset Details:**

- Dataset file: `twitter_disaster.csv`
- File location: `data/raw/twitter_disaster.csv`
- Total original records: 7,613
- Total columns: 5
- Target variable: `target`
- Problem type: Binary Text Classification

**Dataset Columns:**

| Column | Description |
|---|---|
| id | Unique identifier of each tweet |
| keyword | Keyword associated with the tweet |
| location | Location information associated with the tweet |
| text | Actual tweet text |
| target | Classification label (0 or 1) |

**Target Variable:**

- **0:** The tweet is not related to a real disaster.
- **1:** The tweet is related to a real disaster.

**Dataset Characteristics:**

- The dataset contains both disaster-related and non-disaster-related tweets.
- The `keyword` and `location` columns contain missing values.
- The `text` column contains the tweet content used for classification.
- The `target` column provides the actual class labels required for supervised learning.

The original dataset contained 7,613 records. After the initial duplicate and conflicting-label handling, 7,485 records remained. A further cleaned-text conflict analysis excluded 205 records belonging to 55 conflicting groups. Therefore, the final dataset used for model development contained **7,280 records**.

## 5. Data Exploration and Preparation

Data exploration and preparation were performed to understand the dataset, identify data quality issues, and prepare reliable data for model development.

### 5.1 Dataset Loading and Inspection

The dataset was loaded using the Pandas library.

The original dataset contained:

- 7,613 rows
- 5 columns
- Columns: `id`, `keyword`, `location`, `text`, and `target`

Basic inspection was performed using methods such as `head()`, `info()`, and `describe()` to understand the dataset structure, data types, and statistical information.

### 5.2 Missing Value Analysis

Missing values were identified in the original dataset.

- `keyword`: 61 missing values
- `location`: 2,534 missing values
- `text`: No missing values
- `target`: No missing values

A total of 2,595 missing values were found.

The missing values in the keyword and location columns were considered during data preparation. The tweet text and target labels were available for all original records.

### 5.3 Duplicate and Conflicting Record Analysis

Duplicate tweet text was examined to reduce data leakage and improve the reliability of model evaluation.

The initial analysis identified:

- 110 repeated tweet text occurrences.
- 69 repeated tweet text groups.
- 18 groups containing conflicting target labels.
- 55 records belonging to the original conflicting-label groups.

The 55 records belonging to the 18 conflicting groups were excluded. For consistent duplicate groups, one representative record was retained, and a further 73 duplicate records were removed.

After this initial duplicate and conflicting-label handling, 7,485 records remained.

A second analysis was performed using cleaned tweet text. This identified 55 cleaned-text conflict groups containing 205 records. These records were excluded to prevent identical cleaned text with conflicting labels from affecting model development.

After both stages of data quality handling, the final modeling dataset contained **7,280 records**.

### 5.4 Target Variable Distribution

The target variable was analyzed to understand the class distribution in the final modeling dataset.

The final class distribution was:

- Non-disaster tweets (0): 4,173 records.
- Disaster-related tweets (1): 3,107 records.

The dataset contained both classes, with a higher number of non-disaster tweets.

### 5.5 Train-Test Split and Data Leakage Prevention

The final modeling dataset containing 7,280 records was divided into training and testing sets using a group-aware stratified splitting strategy.

`StratifiedGroupKFold` was used with 5 splits, shuffling enabled, and random state 42. One split was used to create the training and testing datasets.

The final split contained:

- Training records: 5,824
- Testing records: 1,456

The class distribution was:

| Dataset | Non-Disaster (0) | Disaster (1) | Total |
|---|---:|---:|---:|
| Complete modeling dataset | 4,173 | 3,107 | 7,280 |
| Training dataset | 3,339 | 2,485 | 5,824 |
| Testing dataset | 834 | 622 | 1,456 |

The grouping strategy ensured that identical cleaned tweet texts did not appear in both the training and testing datasets.

This helped prevent data leakage and provided a more reliable evaluation of model performance.

The training data was used for model development, candidate model comparison, and hyperparameter tuning. Group-based cross-validation was used during model comparison and optimization. The independent test data was reserved for final model evaluation.


## 6. Text Preprocessing

Text preprocessing was performed to clean and normalize the tweet text before feature extraction and model training. Since tweets contain URLs, mentions, hashtags, special characters, and informal language, preprocessing helps make the text more suitable for Natural Language Processing.

### 6.1 Text Cleaning

The original tweet text was copied into a separate working dataset to preserve the original data.

The following cleaning operations were performed:

- HTML entities were converted into their corresponding characters.
- URLs were removed from the tweet text.
- User mentions were removed.
- The `#` symbol was removed while retaining the hashtag word.
- Text was converted into lowercase.
- Unicode text was normalized.
- Extra spaces and unnecessary whitespace were removed.

After cleaning, the dataset contained 7,613 tweet records.

A total of 7,456 tweets were modified during cleaning, while 157 tweets remained unchanged.

The average tweet length decreased from approximately 101.02 characters to 81.50 characters.

### 6.2 Tokenization

Tokenization is the process of dividing text into smaller units called tokens, usually words.

The NLTK Treebank Word Tokenizer was used to tokenize the cleaned tweet text.

Tokenization helped convert each tweet into a sequence of individual words that could be used for further text analysis and feature extraction.

The average number of tokens per tweet was approximately 15.51.

### 6.3 Stopword Removal

Stopwords are commonly occurring words that may carry limited information for certain text analysis tasks.

The English stopword list from Scikit-learn was used to identify and analyze frequently occurring stopwords. A separate filtered-token representation was created to compare the effect of stopword removal while preserving important negation words such as "not", "no", and "never".

Stopword removal was explored as a separate preprocessing experiment. However, the final TF-IDF + Logistic Regression model used the cleaned tweet text without applying separate stopword removal. This allowed important contextual and negation words to remain available during classification.


Special care was taken to preserve important negation words, including:

- not
- no
- nor
- never

These words were retained because they can change the meaning and context of a tweet.

During this process, the following results were obtained:

- Total tokens before stopword removal: 103,230
- Stopwords identified: 38,839
- Negation tokens preserved: 1,107
- Tweets containing negation words: 982

### 6.4 Stemming and Lemmatization

Stemming and lemmatization were applied to study different ways of reducing words to their root or base forms.

**Stemming:** Stemming reduces words by removing prefixes or suffixes. The resulting form may not always be a valid dictionary word.

**Lemmatization:** Lemmatization converts words into their meaningful base or dictionary form.

In this project, the NLTK WordNet Lemmatizer was used with its default noun part-of-speech setting. Therefore, some verb forms may remain unchanged (for example, “running” may remain “running”). These techniques were exploratory and were not applied as separate transformations in the final TF-IDF + Logistic Regression pipeline.

Both techniques were explored as part of the text preprocessing workflow.

### 6.5 Saving the Preprocessed Dataset

After completing the preprocessing operations, the processed dataset was saved as a CSV file.

**Output file:** `disaster_tweets_preprocessed.csv`

**File location:** `data/processed/disaster_tweets_preprocessed.csv`

The processed dataset retained the original tweet information along with the cleaned text and other preprocessing-related columns.

This dataset was used in the subsequent feature engineering and model development stages.

**Dataset Record Count Clarification**

The initial text preprocessing and exploratory feature engineering stages were performed on the original dataset containing 7,613 tweet records. During the initial duplicate and conflicting-label analysis, 128 records were excluded or removed, resulting in 7,485 records. A further cleaned-text conflict analysis excluded 205 records belonging to 55 conflicting groups. Therefore, the final dataset used for model development contained **7,280 records**. The final dataset was divided into 5,824 training records and 1,456 testing records using a stratified group-aware split.

## 7. Feature Engineering

Feature engineering was performed to convert the preprocessed tweet text into numerical representations that could be used for machine learning and deep learning models. Different text-based and additional features were explored to understand their usefulness for disaster tweet classification.

### 7.1 Bag of Words (BoW)

The Bag of Words technique was used to represent tweets based on the frequency of words appearing in the text.

Each tweet was converted into a numerical vector, where each feature represented a word from the vocabulary and its value indicated the word frequency.

The following results were obtained:

- Total tweets processed: 7,613
- Number of vocabulary features: 14,002
- Non-zero matrix values: 62,620
- Matrix shape: (7,613, 14,002)
- Matrix sparsity: Approximately 99.94%

The resulting matrix was highly sparse because each tweet contained only a small number of words compared with the complete vocabulary.

### 7.2 Term Frequency–Inverse Document Frequency (TF-IDF)

TF-IDF was applied to assign importance scores to words based on their frequency in a tweet and their occurrence across the complete collection of tweets.

Unlike simple word counts, TF-IDF gives higher importance to words that are more informative and less common across documents.

The following results were obtained:

- Total tweets processed: 7,613
- Number of vocabulary features: 14,002
- TF-IDF matrix shape: (7,613, 14,002)
- Number of non-zero values: 62,620

TF-IDF provided a numerical representation of tweet text and was used in the subsequent model development process.

**Note:** The initial feature exploration was performed on the complete preprocessed dataset. For final model development, the TF-IDF vectorizer was fitted using training data only, and the fitted transformation was applied to the other data splits to prevent data leakage.

### 7.3 Tweet Metadata Features

In addition to text-based features, tweet metadata was explored to identify whether information such as tweet length and the presence of certain text elements could provide additional classification information.

A metadata feature dataset was created with:

- Total records: 7,613
- Metadata features: 14
- Additional columns: `id` and `target`
- Total columns: 16
- Dataset shape: (7,613, 16)

These features were explored to understand the possible contribution of tweet characteristics to disaster tweet classification.

### 7.4 Sentiment Analysis Features

Sentiment analysis was performed using the VADER sentiment analysis tool to examine the emotional tone of tweets.

The sentiment analysis generated five features:

- Negative sentiment score
- Neutral sentiment score
- Positive sentiment score
- Compound sentiment score
- Sentiment category

The resulting sentiment feature dataset contained:

- Total records: 7,613
- Sentiment features: 5
- Additional columns: `id` and `target`
- Total columns: 7
- Dataset shape: (7,613, 7)

The overall sentiment distribution was:

- Negative sentiment: 48.71%
- Neutral sentiment: 26.43%
- Positive sentiment: 24.87%

The analysis indicated that disaster-related tweets generally showed a more negative sentiment compared with non-disaster tweets.

### 7.5 Word2Vec Embeddings

Word2Vec was explored to represent words as dense numerical vectors and capture semantic relationships between words.

A Word2Vec model with an embedding dimension of 100 was trained on the tweet text.

The following results were obtained:

- Embedding dimension: 100
- Vocabulary size: 6,338 words
- Mean embedding dataset shape: (7,613, 102)
- Token coverage: Approximately 92.32%
- Tweets without any known Word2Vec vectors: 5

Mean word embeddings were generated to obtain a fixed-length numerical representation for each tweet.

**Important Methodological Note:** The Word2Vec model in this feature engineering stage was trained on the complete dataset of 7,613 tweets for exploratory analysis. Therefore, these embeddings are not used directly as final predictive features. To prevent data leakage during final model evaluation, any Word2Vec model used for predictive modelling must be trained using only the training data.


### 7.6 GloVe Embeddings

GloVe was considered as another word embedding technique for capturing semantic relationships between words. However, the required pre-trained GloVe embeddings were not available in the project environment. Therefore, GloVe embeddings were not implemented in this project.

### 7.7 Feature Engineering Summary

The feature engineering stage explored different ways of representing tweet text and extracting additional information.

The main techniques explored were:

1. **Word Frequency Analysis:** Identified frequently occurring words in disaster and non-disaster tweets and examined unusual tokens.
2. **Bag of Words (BoW):** Represented tweets using word-frequency features.
3. **TF-IDF:** Measured the importance of words based on their frequency across tweets.
4. **Tweet Metadata Features:** Extracted additional information related to tweet characteristics.
5. **VADER Sentiment Analysis:** Extracted sentiment-related information from tweet text.
6. **Word2Vec Embeddings:** Generated dense semantic representations of tweets.

These feature representations were explored to understand their usefulness for the classification task. Their performance was further examined during model selection and evaluation.

The feature engineering process provided the numerical representations required for the subsequent model development stage.


## 8. Model Selection and Training

Model selection and training were performed to identify a suitable machine learning or deep learning model for disaster tweet classification. The process included baseline model development, candidate model comparison, hyperparameter tuning, and final model training.

### 8.1 Baseline Model Preparation and Evaluation

After completing the initial feature engineering stage, baseline machine learning models were developed to establish an initial performance benchmark for disaster tweet classification.

**Modeling Dataset Preparation**

The final modeling dataset contained 7,280 records after removing 205 records belonging to 55 conflicting cleaned-text groups.

The dataset was divided using `StratifiedGroupKFold` with five splits, shuffling enabled, and random state 42. The first fold was selected to create the training and testing subsets.

- Total records: 7,280
- Training records: 5,824
- Testing records: 1,456
- Training percentage: 80%
- Testing percentage: 20%

Identical cleaned tweet texts were kept within the same group to prevent overlap between the training and testing datasets.

**Baseline Models**

Two baseline models were developed:

1. Dummy Classifier using the most frequent class strategy.
2. TF-IDF + Logistic Regression using a custom tokenizer and unigram-bigram features.

The TF-IDF vectorizer was fitted using training data only. The fitted transformation was then applied to the independent testing data.

The TF-IDF vocabulary contained 13,088 features.

**Baseline Evaluation Results**

The models were evaluated using the independent testing dataset.

| Evaluation Metric | Dummy Classifier | TF-IDF + Logistic Regression |
|---|---:|---:|
| Accuracy | 57.28% | 80.77% |
| Disaster Precision | 0.00% | 85.33% |
| Disaster Recall | 0.00% | 66.40% |
| Disaster F1-Score | 0.00% | 74.68% |
| Macro F1-Score | 36.42% | 79.59% |
| Weighted F1-Score | 41.72% | 80.30% |

The Logistic Regression model improved accuracy by approximately 23.49 percentage points compared with the Dummy Classifier.

**Confusion Matrix**

The TF-IDF + Logistic Regression model produced the following confusion matrix:

| Actual / Predicted | Non-disaster | Disaster |
|---|---:|---:|
| Non-disaster | 763 | 71 |
| Disaster | 209 | 413 |

The model correctly classified 763 non-disaster tweets and 413 disaster tweets. However, 209 actual disaster tweets were incorrectly classified as non-disaster.

**Baseline Evaluation Summary**

The TF-IDF + Logistic Regression model performed substantially better than the Dummy Classifier and established a useful initial benchmark.

Although the model achieved 80.77% accuracy and 85.33% Disaster Precision, its Disaster Recall was 66.40%, indicating that further improvement was needed to identify more disaster-related tweets.

These baseline results provided an initial reference point for subsequent candidate model comparison, cross-validation, and hyperparameter optimization.

### 8.2 Candidate Models

The following models were considered and evaluated during the model selection process:

1. Text-only Logistic Regression
2. Enhanced Logistic Regression
3. Text-only Random Forest
4. Enhanced Random Forest
5. Bidirectional Long Short-Term Memory (BiLSTM)

The enhanced models used additional numerical features, including tweet metadata and sentiment-related features. The BiLSTM model was explored to evaluate a deep learning approach for text classification.

### 8.3 Model Comparison

The candidate models were compared using group-based cross-validation on the training data. The F1-score was considered an important evaluation metric because it balances precision and recall.

The latest model evaluation results were:

| Model | Cross-Validation Accuracy | Cross-Validation F1-Score |
|---|---:|---:|
| Tuned Text-only Logistic Regression | 79.62% | 75.94% |
| Enhanced Logistic Regression | 79.55% | 75.93% |
| Text-only Random Forest | 77.52% | 71.89% |
| Enhanced Random Forest | 76.15% | 70.59% |
| BiLSTM | 72.65% | 67.28% |

The tuned Text-only Logistic Regression model achieved the highest F1-score among the evaluated models.

The BiLSTM model was evaluated across five folds, with F1-scores of 68.54%, 63.59%, 67.96%, 66.38%, and 69.94%, respectively.

For the enhanced models, 17 numerical features were integrated with TF-IDF text features. These consisted of 13 tweet metadata features and four numerical VADER sentiment scores. The categorical sentiment label was not included as a numerical predictor.

TF-IDF vectorization and numerical scaling were performed within the cross-validation pipelines to prevent preprocessing leakage.

The results showed that Text-only Logistic Regression performed slightly better than Enhanced Logistic Regression. Therefore, Text-only Logistic Regression was selected for final model development.

### 8.4 Hyperparameter Tuning

Hyperparameter tuning was performed to identify a suitable configuration for the selected Text-only Logistic Regression model.

Randomized search was used to explore different hyperparameter combinations.

The tuning process included:

- 12 randomized parameter combinations.
- 5-fold group-based cross-validation.
- A total of 60 model fits.

The best hyperparameter configuration was selected using the training dataset only. The independent test dataset was not used during hyperparameter optimization.

The best parameter configuration obtained was:

| Hyperparameter | Selected Value |
|---|---|
| C | 2 |
| class_weight | balanced |
| ngram_range | (1, 1) |
| min_df | 2 |
| max_df | 0.95 |
| sublinear_tf | False |

These parameters were selected based on the model selection process performed using the training data.

The tuned model achieved a cross-validation F1-score of 75.94%, with an average accuracy of 79.62%.

### 8.5 Final Model Training

After hyperparameter tuning, the selected Text-only Logistic Regression model was trained using the complete training dataset.

The final training dataset contained **5,824 records**, while the independent test dataset contained **1,456 records**.

The TF-IDF vectorizer was fitted using training data only. The same fitted transformation was then applied to the independent test data to prevent data leakage.

The final Logistic Regression model was trained using the selected hyperparameters.

### 8.6 Model Selection Summary

Based on the candidate model comparison and cross-validation results, Text-only Logistic Regression was selected as the final model.

The model achieved a cross-validation accuracy of 79.62% and an F1-score of 75.94%.

After hyperparameter tuning, the selected model was trained on the complete training dataset and prepared for independent test evaluation.

The initial baseline evaluation and subsequent cross-validation experiments provided separate performance benchmarks for model development and selection.

The next chapter evaluates the trained model using classification metrics, confusion matrix, ROC-AUC, Precision-Recall analysis, threshold optimization, and error analysis.


## 9. Model Evaluation and Validation
### 9.1 Initial Test Set Evaluation

The selected Text-only Logistic Regression model was initially evaluated on the independent test dataset containing 1,456 records at the default classification threshold of 0.50.

The evaluation results were:

- Accuracy: 79.40%
- Disaster-class Precision: 77.20%
- Disaster-class Recall: 73.47%
- Disaster-class F1-Score: 75.29%

The confusion matrix was:

| Actual / Predicted | Not Disaster (0) | Disaster (1) |
|---|---:|---:|
| Not Disaster (0) | 699 | 135 |
| Disaster (1) | 165 | 457 |

These results show that the model was able to identify both disaster-related and non-disaster-related tweets, although some classification errors remained.

### 9.2 ROC-AUC and Precision-Recall Analysis

ROC-AUC and Average Precision were used to evaluate the model's ability to distinguish between the two classes across different classification thresholds.

The obtained results were:

- ROC-AUC Score: 0.8619
- Average Precision Score: 0.8622

These scores indicate the model's ability to distinguish between disaster-related and non-disaster-related tweets across different classification thresholds.

### 9.3 Error Analysis

Error analysis was performed to understand the prediction mistakes made by the model at the default threshold of 0.50.

The results were:

- Correct Predictions: 1,156
- Incorrect Predictions: 300
- False Positives: 135
- False Negatives: 165

**False Positive:** A non-disaster tweet incorrectly classified as disaster-related.

**False Negative:** A disaster-related tweet incorrectly classified as non-disaster-related.

This analysis helped identify the types of classification errors made by the model.

### 9.4 Classification Threshold Optimization

The default classification threshold of 0.50 was examined to determine whether another threshold could provide a better balance between precision and recall.

Threshold optimization was performed using a group-aware validation split created from the training data.

The process included:

- Training records used for fitting: 4,659
- Validation records: 1,165
- Group-based cross-validation folds: 4
- Randomized parameter combinations: 12
- Total model fits: 48
- Selected classification threshold: 0.47
- Validation F1-Score at the selected threshold: 75.76%

No identical cleaned tweet text overlapped between the fitting and validation groups.

The threshold was selected using validation data and was not selected using the independent test results.

### 9.5 Final Model Evaluation

After model selection and threshold optimization, the final Logistic Regression model was evaluated on the independent test dataset containing 1,456 records.

The results at the default threshold of 0.50 were:

- Accuracy: 79.40%
- Disaster-class Precision: 77.20%
- Disaster-class Recall: 73.47%
- Disaster-class F1-Score: 75.29%

The results at the optimized threshold of 0.47 were:

- Accuracy: 79.26%
- Disaster-class Precision: 75.72%
- Disaster-class Recall: 75.72%
- Disaster-class F1-Score: 75.72%

The confusion matrix at the optimized threshold of 0.47 was:

| Actual / Predicted | Not Disaster (0) | Disaster (1) |
|---|---:|---:|
| Not Disaster (0) | 683 | 151 |
| Disaster (1) | 151 | 471 |

At threshold 0.47, the model correctly classified 1,154 tweets and incorrectly classified 302 tweets.

Compared with the default threshold of 0.50, the optimized threshold increased disaster-class recall and F1-score. The F1-score improved by approximately 0.43 percentage points, while accuracy and precision decreased slightly.

Therefore, threshold 0.47 was selected for the final saved model because it provided a better balance between precision and recall.

### 9.6 Evaluation Summary

The evaluation process included classification metrics, confusion matrix analysis, ROC-AUC, Average Precision, threshold optimization, and error analysis.

Text-only Logistic Regression was selected based on its cross-validation performance and was further evaluated using an independent test dataset.

At the selected threshold of 0.47, the final model achieved:

- Accuracy: 79.26%
- Disaster-class Precision: 75.72%
- Disaster-class Recall: 75.72%
- Disaster-class F1-Score: 75.72%

These results provide an overall assessment of the model's performance on unseen test data.

**Test Set Evaluation Clarification**

The independent test dataset contained 1,456 records. It was kept separate from model training, cross-validation, hyperparameter tuning, and threshold selection. Model selection and threshold optimization were performed using training and validation data. The independent test dataset was used for final evaluation.


## 10. Model Deployment with Flask Web Application

After completing model training and evaluation, the selected Logistic Regression model was integrated into a Flask web application. The application allows users to enter tweet text and receive a prediction indicating whether the tweet is disaster-related or non-disaster-related.

### 10.1 Saving the Trained Model

The final trained model was saved using Python's Pickle module so that it could be loaded later without training the model again.

**Saved model file:** `disaster_tweet_classifier.pkl`

**File location:** `models/disaster_tweet_classifier.pkl`

The saved model bundle contains the trained classification model, the selected classification threshold of 0.47, the model name, and the class-label mapping.

The saved model was successfully reloaded and verified.

### 10.2 Flask Application Development

Flask was used to develop the web application.

The project contains the following application files:

- `app/app.py` – Flask application backend.
- `app/templates/index.html` – HTML template used for the web interface.
- `models/disaster_tweet_classifier.pkl` – Saved model bundle.

The Flask application loads the saved model and uses it to generate predictions for user-provided tweet text.

### 10.3 Prediction Process

When a user enters a tweet into the application, the following process takes place:

1. The user enters tweet text into the web interface.
2. The tweet text is submitted to the Flask application.
3. The application cleans and normalizes the input text.
4. The fitted TF-IDF vectorizer transforms the cleaned text into numerical features.
5. The trained Logistic Regression model generates a disaster probability.
6. The classification threshold of 0.47 is applied to determine the predicted class.
7. The application displays the predicted category and disaster probability.

The inference-time text cleaning process includes HTML entity conversion, URL removal, user-mention removal, hashtag-symbol removal while retaining the hashtag word, Unicode NFC normalization, lowercase conversion, and whitespace normalization.

The application uses the saved TF-IDF vectorizer directly for feature transformation. Separate stopword removal, stemming, and lemmatization are not applied during inference.

### 10.4 Running the Web Application

The Flask application was executed locally using the project's Python environment.

The following command was used:

```bash
python .\app\app.py
```

After starting the application, the following local address was opened in a web browser:

```text
https://project-7-disaster-tweet-classification.onrender.com/
```

This allowed the application to be accessed locally for testing.

### 10.5 Application Testing

Automated HTTP tests were performed to verify the main application routes and input validation.

| Test Case | Observed HTTP Status |
|---|---:|
| Open the home page (`GET /`) | 200 |
| Submit a disaster-related tweet (`POST /predict`) | 200 |
| Submit a non-disaster-related tweet (`POST /predict`) | 200 |
| Submit empty tweet text | 400 |

The application successfully returned predictions for both disaster-related and non-disaster-related inputs. An example disaster-related test input produced a disaster probability of approximately 83.6% at the selected threshold of 0.47.

The automated HTTP tests confirmed that the main routes and empty-input validation were functioning correctly. Manual browser verification was treated as a separate testing step.

### 10.6 Deployment Summary

The trained Logistic Regression model was successfully saved, reloaded, and integrated into a Flask web application. The application was executed locally and its main HTTP routes were tested.

The current implementation demonstrates local web application functionality. Public cloud deployment and a publicly accessible URL have not yet been implemented.

## 11. Results and Discussion

The Disaster Tweet Classification project involved data exploration, text preprocessing, feature engineering, model comparison, hyperparameter tuning, model evaluation, and Flask web application development.

This chapter discusses the important findings and observations obtained during these stages without repeating the detailed evaluation tables presented in the previous chapters.

### 11.1 Model Selection Discussion

Five candidate models were evaluated using group-based cross-validation, including Logistic Regression, Random Forest, and BiLSTM-based approaches.

The tuned Text-only Logistic Regression model achieved the highest cross-validation F1-score among the evaluated models. Enhanced Logistic Regression performed very closely, but the addition of metadata and sentiment features did not provide a meaningful improvement.

The Random Forest and BiLSTM models achieved lower F1-scores in the experiments conducted.

Based on these results, Text-only Logistic Regression was selected for final model development.

The detailed model comparison results are presented in Chapter 8.

### 11.2 Final Model Performance Discussion

The selected Logistic Regression model was evaluated using an independent test dataset that was kept separate from model training and hyperparameter tuning.

The final evaluation showed that the model could identify both disaster-related and non-disaster-related tweets.

Classification threshold optimization improved the balance between disaster-class precision and recall compared with the default threshold. However, this improvement involved a slight reduction in accuracy.

The final model evaluation metrics, confusion matrices, ROC-AUC, Average Precision, and threshold comparison are presented in Chapter 9.

### 11.3 Error Analysis Discussion

The error analysis showed that the model still made incorrect predictions on some tweets.

These errors may occur because disaster-related words can also appear in ordinary conversations, figurative expressions, or contexts that do not describe actual disasters.

The results highlight the difficulty of understanding the complete meaning and context of short social media messages using traditional text-based classification techniques.

The detailed error analysis and confusion matrices are presented in Chapter 9.

### 11.4 Flask Application Discussion

The trained Logistic Regression model was successfully integrated into a Flask web application.

The application accepts tweet text as input and displays the predicted category along with the disaster probability.

Automated HTTP testing confirmed that the main application routes and empty-input validation were functioning correctly.

The application currently runs in the local development environment. Public cloud deployment has not yet been implemented.

The application development and testing details are presented in Chapter 10.

### 11.5 Overall Discussion

The project demonstrates that TF-IDF-based Logistic Regression can provide a practical approach to disaster tweet classification.

The experiments showed that a traditional machine learning model can perform competitively for this binary text classification task without requiring a more complex deep learning architecture.

The project also highlighted the importance of careful text preprocessing, duplicate and conflicting-label handling, group-aware validation, data leakage prevention, and classification threshold selection.

Although the developed system can classify disaster-related and non-disaster-related tweets, it does not fully understand complex language, sarcasm, or context-dependent expressions.

Further improvements could include larger and more diverse datasets, multilingual text processing, transformer-based models, and public cloud deployment.

## 12. Limitations and Future Scope

Although the Disaster Tweet Classification project successfully developed and tested a machine learning model through a local Flask web application, certain limitations remain. These limitations should be considered when interpreting the model's performance and applying it to real-world disaster-related information.

### 12.1 Dataset Size

The original dataset contained 7,613 tweet records. After the initial duplicate and conflicting-label handling, 7,485 records remained. A further cleaned-text conflict analysis excluded 205 records belonging to 55 conflicting groups.

Therefore, the final modeling dataset contained **7,280 records**, which was divided into 5,824 training records and 1,456 testing records.

The dataset is relatively limited in size compared with the large volume of messages generated on social media during real emergencies. A larger and more diverse dataset could provide additional examples and potentially improve the model's generalization ability.

The project guideline referred to a dataset containing 10,000 hand-classified tweets. However, the available dataset provided for this project contained 7,613 records. Therefore, all exploratory analysis and model development were performed using the available dataset, and the actual dataset size has been reported transparently.

### 12.2 Dataset and Language Limitations

The dataset mainly contains English-language tweets. Therefore, the developed model may not perform reliably on tweets written in other languages or in a mixture of multiple languages.

Social media users frequently use abbreviations, spelling variations, regional expressions, and informal language. Such variations may affect the model's ability to understand the actual meaning of a tweet.

### 12.3 Context and Semantic Understanding

Disaster-related language can be complex and context-dependent. Words such as "fire", "flood", "crash", and "explosion" may be used in both real disaster situations and ordinary conversations.

The TF-IDF-based Logistic Regression model mainly learns patterns from the words and their statistical importance. It does not fully understand the deeper meaning, intention, sarcasm, or complete context of a tweet.

Consequently, some tweets may be incorrectly classified even when they contain disaster-related words.

### 12.4 Classification Errors

The final model achieved an F1-score of 75.72% on the independent test dataset at the selected threshold of 0.47.

The final confusion matrix contained:

- False Positives: 151
- False Negatives: 151

These errors indicate that the model may sometimes classify a non-disaster tweet as disaster-related or fail to identify an actual disaster-related tweet.

Therefore, model predictions should not be treated as a replacement for human verification, particularly in emergency response situations.

### 12.5 Feature Representation Limitations

Different feature engineering techniques were explored, including Bag of Words, TF-IDF, tweet metadata, VADER sentiment analysis, and Word2Vec embeddings.

However, the final selected model used TF-IDF text features with Logistic Regression. Additional metadata and sentiment features did not provide a meaningful improvement over the text-only Logistic Regression model in the evaluated experiments.

Word2Vec was explored as an embedding technique, while GloVe was not implemented because the required pre-trained embeddings were unavailable in the project environment.

### 12.6 Deployment Limitations

The trained model was integrated into a Flask web application and tested locally. Automated HTTP tests verified the main application routes and empty-input validation.

However, public cloud deployment has not yet been implemented. Therefore, the application is currently accessible only in the local development environment and does not have a publicly accessible URL.

### 12.7 Increasing Dataset Size

The model can be trained using a larger and more diverse collection of disaster-related and non-disaster-related tweets. Additional labelled data from different disaster events and geographical regions may improve the model's ability to generalize.

### 12.8 Multilingual Tweet Classification

Future versions can include tweets written in Hindi and other languages. Multilingual NLP techniques and language-specific preprocessing can help extend the system to a wider range of social media users.

### 12.9 Advanced NLP Models

Transformer-based models such as BERT and DistilBERT can be explored to improve contextual understanding. These models may help identify the actual meaning of tweets more effectively than traditional word-frequency-based approaches.

### 12.10 Improved Semantic Feature Engineering

Additional experiments can be conducted using pre-trained Word2Vec and GloVe embeddings, contextual embeddings, and other semantic representations to examine whether they improve classification performance.

### 12.11 Model Performance Optimization

Further experiments can be performed with different classification algorithms, hyperparameter configurations, feature selection techniques, and threshold values. Model performance can also be monitored on new and previously unseen tweet data.

### 12.12 Real-Time Tweet Classification

The system can be extended to process incoming social media messages in real time, subject to the availability of suitable and authorized data sources or APIs.

This could help identify potentially disaster-related messages more quickly during emergency situations.

### 12.13 Public Cloud Deployment

The existing Flask web application can be deployed on a cloud platform to make it accessible through a public URL.

Cloud deployment would allow users to access the classification system without running the application on their own computers.

### 12.14 User Interface and Application Improvements

The web application can be improved by adding features such as prediction history, downloadable results, batch tweet classification, visual summaries, and a more responsive user interface.

These improvements could make the system more convenient and useful for practical applications.

---

## 13. Conclusion and References

The Disaster Tweet Classification project successfully demonstrates the application of Natural Language Processing and Machine Learning techniques to identify whether a tweet describes a real disaster or a non-disaster situation.

The project followed a structured machine learning workflow that included dataset understanding, exploratory data analysis, data cleaning, text preprocessing, feature engineering, model training, model comparison, hyperparameter tuning, model evaluation, and Flask web application development.

The original dataset contained 7,613 tweet records. After duplicate and conflicting-label analysis, the final modeling dataset contained **7,280 records**. These records were divided into 5,824 training records and 1,456 independent testing records using a group-aware stratified splitting strategy to reduce data leakage.

Different feature engineering techniques were explored, including Bag of Words, TF-IDF, tweet metadata, VADER sentiment analysis, and Word2Vec embeddings. Multiple machine learning and deep learning models were also evaluated.

Among the evaluated models, tuned Text-only Logistic Regression achieved the highest cross-validation F1-score of **75.94%** with an accuracy of **79.62%**. Therefore, it was selected as the final model.

After classification threshold optimization, the final model was evaluated on the independent test dataset at a threshold of 0.47 and achieved:

- Accuracy: **79.26%**
- Disaster-class Precision: **75.72%**
- Disaster-class Recall: **75.72%**
- Disaster-class F1-Score: **75.72%**
- ROC-AUC Score: **0.8619**
- Average Precision Score: **0.8622**

The final trained model was saved using Pickle and successfully reloaded for prediction. It was also integrated into a Flask web application that accepts tweet text and displays the predicted category along with the disaster probability.

Automated HTTP testing confirmed that the main application routes and input validation were functioning correctly. The application was tested locally; public cloud deployment remains a future task.

Overall, this project provided practical experience in NLP, text preprocessing, feature engineering, model comparison, group-based validation, classification threshold optimization, model evaluation, and web application development. It demonstrates how machine learning can support the initial classification of disaster-related social media messages.

---

### References

The following datasets, libraries, frameworks, and technical resources were used during the development of this project.

1. Kaggle — Real or Not? NLP with Disaster Tweets dataset and competition: https://www.kaggle.com/competitions/nlp-getting-started

2. Scikit-learn Documentation — Machine Learning and Model Evaluation: https://scikit-learn.org/stable/

3. NLTK Documentation — Natural Language Toolkit: https://www.nltk.org/

4. Flask Documentation — Web Application Development: https://flask.palletsprojects.com/

5. Gensim Documentation — Word2Vec and Word Embeddings: https://radimrehurek.com/gensim/

6. VADER Sentiment Analysis — GitHub Repository: https://github.com/cjhutto/vaderSentiment

7. Python Documentation: https://docs.python.org/3/

8. Pandas Documentation: https://pandas.pydata.org/docs/

9. Matplotlib Documentation: https://matplotlib.org/stable/

10. Seaborn Documentation: https://seaborn.pydata.org/

*Note: The dataset size and experimental results reported in this document are based on the actual dataset and project execution results.*





