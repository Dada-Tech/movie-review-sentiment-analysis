# Movie Review Sentiment Analysis

A Naive Bayes classifier written from scratch, served as a Flask app in Docker. Type a movie review and the face reacts to how you felt about it.

**85.3% accuracy on 4,920 reviews it had never seen**, after training on 19,680.

| Positive | Negative | Very negative |
| :-: | :-: | :-: |
| ![Happy face](demo-media/movie-sentiment-positive.gif) | ![Annoyed face](demo-media/movie-sentiment-negative-sad.gif) | ![Angry face](demo-media/movie-sentiment-negative-angry.gif) |

## How it works

1. **Clean:** remove HTML, punctuation and stopwords, then reduce each word to its stem.
2. **Train:** count how often each word appears in positive and negative reviews, and turn the counts into a weight per word, with add-one smoothing.
3. **Score:** add up the weights of the words in a new review. Above zero is positive, and a very low score gets the angry face.

The training and scoring code uses only the Python standard library. NLTK supplies the stopword list and the stemmer, and scikit-learn is used only to split the data and measure the results.

## Results

| | Precision | Recall | F1 | Reviews |
| :-- | --: | --: | --: | --: |
| Negative | 0.837 | 0.873 | 0.855 | 2,431 |
| Positive | 0.870 | 0.834 | 0.852 | 2,489 |

![Confusion matrix](confusion_matrix.png)

The classes are close to evenly split, so always guessing "positive" would score about 51%. Duplicate reviews were removed before splitting, so no review appears in both training and test data.

**Main limitation:** the model scores each word on its own, so it misses negation. "Not a wonderful film, and not brilliant" is classified as positive. Counting word pairs, or using a model that reads words in context, would be the next step.

## Run it

```bash
docker compose up --build
```

Then open http://localhost:5001.

To retrain the model or run the tests:

```bash
pip install -r requirements-dev.txt
python train.py
pytest
```

## What's in this repo

| File | What it is |
| :-- | :-- |
| [`text_classifier.py`](text_classifier.py) | The classifier |
| [`train.py`](train.py) | Trains, evaluates and saves the model |
| [`app.py`](app.py) | The Flask app |
| [`movie-review.ipynb`](movie-review.ipynb) | Walkthrough of the data, the model and its mistakes |
| [`tests/`](tests) | Tests for the app and classifier |

## Credits

* Animated face: [benjyring on CodePen](https://codepen.io/benjyring/pen/YmPRZx)
* Form design: [krisantuswanandi on CodePen](https://codepen.io/krisantuswanandi/pen/KxrgeZ)
