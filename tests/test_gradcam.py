from PIL import Image

from src.gradcam import generate_gradcam
from src.model import predict_image


def test_gradcam_image():
    image = Image.new('RGB', (120, 80), 'green')
    prediction, confidence = predict_image(image)

    heatmap = generate_gradcam(image, prediction)

    assert heatmap.size == image.size
    assert heatmap.mode == 'RGB'
