"""Web app that classifies movie reviews as positive or negative."""

from pathlib import Path

from flask import Flask, jsonify, render_template, request

import text_classifier

MODEL = Path(__file__).parent / 'movie_sentiment_model_parameters.json'

# reviews scoring below this are shown as angry instead of annoyed
ANGRY_THRESHOLD = -5


def choose_reaction(score):
    """
    Pick how the face reacts to a review
    :param score: log odds that the review is positive
    :return: mood (a css class) and message
    """
    if score > 0:
        return 'happy', 'Awesome! Glad you enjoyed it!'
    if score > ANGRY_THRESHOLD:
        return 'annoyed', "Sorry you didn't enjoy that movie..."
    return 'angry', "I agree. Let's demand a refund!"


def create_app():
    """
    App creation factory
    :return: flask app ready to be deployed
    """
    app = Flask(__name__)
    logprior, loglikelihood = text_classifier.load_model(MODEL)

    @app.route('/', methods=['GET'])
    def main():
        return render_template('index.html')

    @app.route('/predict', methods=['POST'])
    def predict_review():
        data = request.get_json(silent=True)
        review = data.get('review') if isinstance(data, dict) else None

        if not isinstance(review, str) or not review.strip():
            return jsonify({'error': 'Please write a review first.'}), 400

        score = text_classifier.score_review(review, logprior, loglikelihood)
        mood, prediction = choose_reaction(score)

        return jsonify({'prediction': prediction, 'mood': mood})

    return app
