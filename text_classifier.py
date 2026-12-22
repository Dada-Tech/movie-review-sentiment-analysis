"""Naive Bayes sentiment classifier, written from scratch."""

import json
import math
import re
import string
from collections import Counter
from functools import lru_cache

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

POSITIVE = 'positive'
NEGATIVE = 'negative'

stemmer = PorterStemmer()


@lru_cache(maxsize=1)
def get_stopwords():
    """
    Load the English stopwords, downloading them the first time
    :return: set of stopwords
    """
    try:
        words = stopwords.words('english')
    except LookupError:
        nltk.download('stopwords', quiet=True)
        words = stopwords.words('english')

    # punctuation is removed from reviews, so "don't" has to match as "dont"
    return frozenset(remove_punctuation(word) for word in words)


def remove_punctuation(text):
    return text.translate(str.maketrans('', '', string.punctuation))


@lru_cache(maxsize=None)
def stem(word):
    return stemmer.stem(word)


def clean_review(review):
    """
    Turn a review into a list of normalized words
    :param review: raw review text
    :return: list of lowercase, stemmed words without HTML, punctuation or stopwords
    """
    text = re.sub(r'<[^>]+>', ' ', review)
    words = remove_punctuation(text).lower().split()

    return [stem(word) for word in words if word not in get_stopwords()]


def train_naive_bayes(reviews, sentiments):
    """
    Train the classifier
    :param reviews: raw reviews
    :param sentiments: "positive" or "negative" for each review
    :return: logprior, and a dictionary of word -> log(P(word | positive) / P(word | negative))
    """
    word_counts = {POSITIVE: Counter(), NEGATIVE: Counter()}
    review_counts = Counter()

    for review, sentiment in zip(reviews, sentiments):
        word_counts[sentiment].update(clean_review(review))
        review_counts[sentiment] += 1

    vocabulary = word_counts[POSITIVE].keys() | word_counts[NEGATIVE].keys()

    # add-one (Laplace) smoothing, so an unseen word never has zero probability
    positive_total = sum(word_counts[POSITIVE].values()) + len(vocabulary)
    negative_total = sum(word_counts[NEGATIVE].values()) + len(vocabulary)

    logprior = math.log(review_counts[POSITIVE] / review_counts[NEGATIVE])
    loglikelihood = {
        word: math.log((word_counts[POSITIVE][word] + 1) / positive_total)
              - math.log((word_counts[NEGATIVE][word] + 1) / negative_total)
        for word in sorted(vocabulary)
    }

    return logprior, loglikelihood


def score_review(review, logprior, loglikelihood):
    """
    Score a review
    :return: log odds that the review is positive. Words not seen in training are ignored
    """
    return logprior + sum(loglikelihood.get(word, 0) for word in clean_review(review))


def predict(review, logprior, loglikelihood):
    """
    Classify a review
    :return: "positive" or "negative"
    """
    return POSITIVE if score_review(review, logprior, loglikelihood) > 0 else NEGATIVE


def save_model(path, logprior, loglikelihood):
    # five decimals is plenty, and keeps the file small
    rounded = {word: round(value, 5) for word, value in loglikelihood.items()}

    with open(path, 'w') as file:
        json.dump({'logprior': logprior, 'loglikelihood': rounded}, file)


def load_model(path):
    """
    Load a trained model
    :return: logprior and loglikelihood
    """
    with open(path) as file:
        model = json.load(file)

    return model['logprior'], model['loglikelihood']
