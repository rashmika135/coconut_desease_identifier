import pandas as pd
from PIL import Image

from src.dataset import CoconutDataset
from src.preprocess import transform


def test_dataset_label(tmp_path):
    image_path = tmp_path / 'leaf.jpg'
    Image.new('RGB', (100, 100), 'green').save(image_path)

    dataframe = pd.DataFrame([{
        'image_path': str(image_path),
        'label': 'Healthy'
    }])

    dataset = CoconutDataset(dataframe, transform)
    image, label = dataset[0]

    assert image.shape == (3, 224, 224)
    assert label == 0
