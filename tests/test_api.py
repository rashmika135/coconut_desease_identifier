import io
import base64

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from src.classes import class_names


client = TestClient(app)


def test_health():
    response = client.get('/health')

    assert response.status_code == 200
    assert response.json() == {'status': 'ok'}


def test_predict():
    image = Image.new('RGB', (100, 100), 'green')
    image_file = io.BytesIO()
    image.save(image_file, format='PNG')
    image_file.seek(0)

    response = client.post('/predict', files={
        'file': ('leaf.png', image_file, 'image/png')
    })

    assert response.status_code == 200

    result = response.json()
    assert result['prediction'] in class_names
    assert 0 <= result['confidence'] <= 1
    heatmap_data = base64.b64decode(result['heatmap'])
    heatmap = Image.open(io.BytesIO(heatmap_data))
    assert heatmap.size == (100, 100)


def test_invalid_file():
    response = client.post('/predict', files={
        'file': ('test.txt', b'hello', 'text/plain')
    })

    assert response.status_code == 400


def test_corrupted_image():
    response = client.post('/predict', files={
        'file': ('leaf.png', b'not an image', 'image/png')
    })

    assert response.status_code == 400


def test_missing_file():
    response = client.post('/predict')

    assert response.status_code == 422
