import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
import app as web
import text_classifier


@pytest.fixture
def client():
    return web.create_app().test_client()


@pytest.mark.parametrize('review, moods', [
    ('A wonderful film with brilliant acting. I loved it!', ['happy']),
    ('Boring, predictable and a complete waste of time.', ['annoyed', 'angry']),
])
def test_predict(client, review, moods):
    response = client.post('/predict', json={'review': review})
    assert response.status_code == 200
    assert response.json['mood'] in moods


@pytest.mark.parametrize('body', [{}, {'review': ' '}, {'review': 5}, []])
def test_invalid_reviews_are_rejected(client, body):
    assert client.post('/predict', json=body).status_code == 400


def test_home_page_loads(client):
    assert client.get('/').status_code == 200


def test_clean_review():
    cleaned = text_classifier.clean_review("I didn't enjoy it!<br />Boring MOVIES")
    assert cleaned == ['enjoy', 'bore', 'movi']


def test_training_learns_from_both_classes():
    logprior, weights = text_classifier.train_naive_bayes(
        ['great fun', 'awful mess'], ['positive', 'negative'])
    assert logprior == 0
    assert weights['great'] > 0 > weights['mess']
