from torchvision import transforms


RGB_MEAN = (0.485, 0.456, 0.406)
RGB_STD = (0.229, 0.224, 0.225)
GRAYSCALE_MEAN = (0.5,)
GRAYSCALE_STD = (0.5,)


def create_transforms(image_size=64, preprocessing="before", grayscale=False):
    resize_and_tensor = [
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ]

    if preprocessing == "before":
        transform = transforms.Compose(resize_and_tensor)
        return transform, transform

    mean = GRAYSCALE_MEAN if grayscale else RGB_MEAN
    std = GRAYSCALE_STD if grayscale else RGB_STD

    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    evaluation_transform = transforms.Compose(
        [
            *resize_and_tensor,
            transforms.Normalize(mean, std),
        ]
    )
    return train_transform, evaluation_transform
