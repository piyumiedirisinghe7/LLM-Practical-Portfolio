# Lab 1 - Sentiment Analysis Using Traditional Machine Learning

## Laboratory Session
Lab 1, Sentiment Analysis with TF-IDF/BOW and traditional ML, Completed on 2026-11-28.

## Objective
To practise basic NLP tasks by building a sentiment classifier using traditional machine learning: preprocessing text, converting it to Bag-of-Words features, training Naive Bayes and Logistic Regression models, and evaluating them.
## Tasks and Implementation
Notebook: [lab01_sentiment_analysis.ipynb](notebook/lab01_sentiment_analysis.ipynb)

1. **Load data:** Loaded the UCI Sentiment Labelled Sentences dataset (Amazon, IMDb and Yelp files, 2,748 labelled sentences in total) with pandas and combined the three files.
2. **Preprocess:** Converted text to lowercase, removed punctuation and special characters, removed extra whitespace, and created a `clean_text` column. Compared original and cleaned text.
3. **Explore:** Displayed positive and negative examples, and found the most frequent words for each class after removing stop words (NLTK), shown as bar charts.
4. **Split:** Split the data into training (2,198) and test (550) sets.
5. **Bag-of-Words:** Used `CountVectorizer`, fitted on the training set only, giving a vocabulary of 4,737 words.
6. **Train models:** Trained Multinomial Naive Bayes and Logistic Regression.
7. **Evaluate:** Measured accuracy, precision, recall, F1-score and confusion matrices on the test set.
8. **Test new sentences:** Predicted the sentiment of new sentences, applying the same cleaning function as the training data.
## Results and Evidence
### Dataset
2,748 labelled sentences (1,386 positive, 1,362 negative).

![Dataset loaded](screenshots/01-dataset.png)

### Preprocessing
Original text compared with the cleaned `clean_text` column.

![Preprocessing comparison](screenshots/02-preprocessing.png)

### Most frequent words by sentiment
![Top words by sentiment](screenshots/03-top-words.png)

### Model performance (test set, 550 sentences)

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| Naive Bayes | 0.8145 | 0.82 | 0.81 | 0.81 |
| Logistic Regression | 0.8345 | 0.84 | 0.83 | 0.83 |

![Naive Bayes report](screenshots/04a-results-nb.png)
![Logistic Regression report](screenshots/04b-results-logreg.png)

### Confusion matrices
![Confusion matrices](screenshots/05-confusion-matrix.png)

### Predictions on new sentences
![Test sentences](screenshots/06-test-sentences.png)
## Observations
- Logistic Regression (0.8345) performed slightly better than Naive Bayes (0.8145), and false negatives dropped from 64 to 51. This is probably because Logistic Regression learns feature weights jointly and handles correlated features better, whereas Naive Bayes assumes the features are independent.
- Both classes shared many frequent words (phone, movie, food) because the dataset combines Amazon, IMDb and Yelp reviews from different domains, so word frequency alone does not separate sentiment well.
- Bag-of-Words ignores context. The sentence "it was an average movie nothing special" was predicted as Negative, probably because the model has only two classes and words such as "nothing" are associated with negative reviews in the training data.
## Learning Outcomes
- I found that cleaning text (lowercasing, stripping punctuation) and turning it into Bag-of-Words features with CountVectorizer is a straightforward but important first step.
- I learned to train Naive Bayes and Logistic Regression classifiers, and to compare them using accuracy, precision, recall, F1-score and confusion matrices.
- I understood why the vectorizer must be fitted on the training data only, to avoid data leakage and keep the evaluation honest.
## AI Use Declaration (this lab)
Claude was used for technical guidance (explaining steps, hints, and help with Git/terminal commands) and for feedback on my results and observations. The notebook was run by me, and the results, screenshots and observations are my own work.