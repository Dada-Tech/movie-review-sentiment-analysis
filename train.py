"""Train the classifier, evaluate it on reviews it has never seen, and save it."""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split

import text_classifier

DATASET = 'movie_reviews.csv'
MODEL = 'movie_sentiment_model_parameters.json'


def load_data():
    """
    Load the reviews without duplicates, so no review can be in both train and test
    :return: dataframe with "review" and "sentiment" columns
    """
    return pd.read_csv(DATASET).drop_duplicates('review')


def main():
    df = load_data()
    train, test = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df['sentiment'])

    logprior, loglikelihood = text_classifier.train_naive_bayes(
        train['review'], train['sentiment'])

    predictions = [text_classifier.predict(review, logprior, loglikelihood)
                   for review in test['review']]

    print(f'trained on {len(train)} reviews, tested on {len(test)}\n')
    print(classification_report(test['sentiment'], predictions, digits=3))

    ConfusionMatrixDisplay.from_predictions(
        test['sentiment'], predictions, cmap='Blues', colorbar=False)
    plt.title(f'Predictions on {len(test):,} unseen reviews')
    plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')

    text_classifier.save_model(MODEL, logprior, loglikelihood)


if __name__ == '__main__':
    main()
