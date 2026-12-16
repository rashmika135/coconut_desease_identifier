import torch
from PIL import Image

from src.preprocess import transform


def test_image_shape():
    image = Image.new('RGB', (300, 150), 'green')
    result = transform(image)

    assert result.shape == (3, 224, 224)


def test_tensor_type():
    image = Image.new('RGB', (100, 100))
    result = transform(image)

    assert result.dtype == torch.float32


def test_normalization():
    image = Image.new('RGB', (100, 100), 'black')
    result = transform(image)

    expected = torch.tensor([
        -0.485 / 0.229,
        -0.456 / 0.224,
        -0.406 / 0.225
    ])

    assert torch.allclose(result[:, 0, 0], expected, atol=0.00001)
