import torch
import torch.nn.functional as F
from PIL import Image

from src.classes import class_names
from src.model import get_model
from src.preprocess import transform


def generate_gradcam(image, predicted_class):
    model = get_model()
    image = image.convert('RGB')
    image_tensor = transform(image).unsqueeze(0)

    activations = None
    gradients = None

    def save_gradient(gradient):
        nonlocal gradients
        gradients = gradient.detach()

    def save_activation(module, inputs, output):
        nonlocal activations
        activations = output.detach()
        output.register_hook(save_gradient)

    hook = model.layer4[-1].conv2.register_forward_hook(save_activation)

    try:
        with torch.enable_grad():
            model.zero_grad(set_to_none=True)
            output = model(image_tensor)
            class_index = class_names.index(predicted_class)
            output[0, class_index].backward()
    finally:
        hook.remove()
        model.zero_grad(set_to_none=True)

    weights = gradients.mean(dim=(2, 3), keepdim=True)
    heatmap = torch.relu((weights * activations).sum(dim=1, keepdim=True))
    heatmap = F.interpolate(
        heatmap, size=(image.height, image.width),
        mode='bilinear', align_corners=False
    )[0, 0]

    heatmap = heatmap - heatmap.min()
    if heatmap.max() > 0:
        heatmap = heatmap / heatmap.max()

    mask = Image.fromarray((heatmap.cpu().numpy() * 150).astype('uint8'))
    highlight = Image.new('RGB', image.size, (255, 55, 0))

    return Image.composite(highlight, image, mask)
