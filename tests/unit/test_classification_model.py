
import torch.nn as nn

from src.models.classification_model import (
    DeeperDetectionModel,
    create_detection_model
)


def test_model_initialization():

    model = DeeperDetectionModel()

    assert isinstance(model, nn.Module)


def test_model_output_classes():

    model = DeeperDetectionModel(num_classes=4)

    assert model.fc.out_features == 4
    assert model.fc.in_features == 2048


def test_create_detection_model():

    model = create_detection_model(num_classes=4)

    assert isinstance(model, DeeperDetectionModel)
