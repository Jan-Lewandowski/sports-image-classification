from sklearn.neighbors import KNeighborsClassifier
from torch import nn
from torchvision.models import (
    MobileNet_V3_Small_Weights,
    ResNet18_Weights,
    mobilenet_v3_small,
    resnet18,
)


def create_knn_classifier(n_neighbors=5, weights="distance", metric="euclidean"):
    return KNeighborsClassifier(
        n_neighbors=n_neighbors,
        weights=weights,
        metric=metric,
        n_jobs=-1,
    )


class SimpleMLP(nn.Module):
    def __init__(
        self,
        image_size=64,
        input_channels=3,
        hidden_sizes=(512, 128),
        dropout=0.3,
        num_classes=22,
    ):
        super().__init__()

        layers = [nn.Flatten()]
        input_size = input_channels * image_size * image_size

        for hidden_size in hidden_sizes:
            layers.extend(
                [
                    nn.Linear(input_size, hidden_size),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            input_size = hidden_size

        layers.append(nn.Linear(input_size, num_classes))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class SimpleCNN(nn.Module):
    def __init__(
        self,
        input_channels=3,
        channels=(32, 64, 128),
        dropout=0.3,
        num_classes=22,
    ):
        super().__init__()

        feature_layers = []
        current_channels = input_channels

        for output_channels in channels:
            feature_layers.extend(
                [
                    nn.Conv2d(current_channels, output_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(output_channels),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                ]
            )
            current_channels = output_channels

        feature_layers.append(nn.AdaptiveAvgPool2d((1, 1)))
        self.features = nn.Sequential(*feature_layers)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(current_channels, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


class AdvancedCNN(nn.Module):
    def __init__(
        self,
        input_channels=3,
        channels=(32, 64, 128, 256),
        dropout=0.4,
        num_classes=22,
    ):
        super().__init__()

        feature_layers = []
        current_channels = input_channels

        for output_channels in channels:
            feature_layers.extend(
                [
                    nn.Conv2d(current_channels, output_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(output_channels),
                    nn.ReLU(),
                    nn.Conv2d(output_channels, output_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(output_channels),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Dropout2d(dropout / 2),
                ]
            )
            current_channels = output_channels

        self.features = nn.Sequential(
            *feature_layers,
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(current_channels, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def create_resnet18_transfer(
    num_classes=22,
    dropout=0.3,
    pretrained=True,
):
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)

    input_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(input_features, num_classes),
    )
    return model


def create_mobilenet_v3_transfer(
    num_classes=22,
    dropout=0.3,
    pretrained=True,
):
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_small(weights=weights)

    input_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(input_features, num_classes)
    model.classifier[2] = nn.Dropout(dropout)
    return model


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
