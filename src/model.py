
import torch.nn as nn
from torchvision import models


def build_model(num_classes=14, pretrained=True):
    """
    Build a DenseNet121 model for multi-label chest X-ray classification.
    """

    if pretrained:
        weights = models.DenseNet121_Weights.DEFAULT
    else:
        weights = None

    model = models.densenet121(weights=weights)

    # Replace the original ImageNet classifier.
    input_features = model.classifier.in_features

    model.classifier = nn.Linear(
        input_features,
        num_classes
    )

    return model
