import torch
from PIL import Image

from src.classes import class_names
from src.model import get_model, predict_image


def test_model_loading():
    model = get_model()

    assert model is not None
    assert model.training is False
    assert model.fc.out_features == len(class_names) == 5


def test_model_output():
    model = get_model()
    image = torch.zeros(1, 3, 224, 224)

    with torch.no_grad():
        output = model(image)

    assert output.shape == (1, 5)
    assert torch.isfinite(output).all()


def test_prediction():
    image = Image.new('RGB', (100, 100), 'green')
    prediction, confidence = predict_image(image)

    assert prediction in class_names
    assert 0 <= confidence <= 1
