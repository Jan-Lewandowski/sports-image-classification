# Classification of Sports Images

## 1. Goal and Nature of the Project

The goal of the project was to investigate the effectiveness of different methods for classifying images depicting sports disciplines. The task was treated as a research process: subsequent models and modifications resulted from the outcomes of earlier experiments rather than being merely independent implementations.

The work began with data analysis and a simple kNN classifier. Next, an MLP, convolutional models, and models using transfer learning were implemented. In parallel, the impact of preprocessing and augmentation was examined. The best model was selected based on the validation set and then fine-tuned and comparatively evaluated on the test set.

The problem is a multi-class classification covering 22 classes. The primary comparison metrics are accuracy and macro-F1. Macro-F1 is particularly important because it gives every class equal weight regardless of its size.

## 2. Dataset Analysis

The dataset is located in the `data` directory, and its manifest is in `data/cleaned.csv`. The manifest contains the relative path of an image and its corresponding label.

The images used come from the
[Sports Image Dataset](https://www.kaggle.com/datasets/sovitrath/sports-image-dataset)
published on Kaggle. The dataset contains photographs depicting
various sports disciplines along with assigned class labels.

The data analysis showed:

- 11,524 records and 11,524 existing files;
- no missing files listed in the manifest;
- 22 sports classes;
- from 376 images for the `kabaddi` class to 741 for the `badminton` class;
- a predominance of the JPG format, but also the presence of JPEG, PNG, GIF, and BMP files;
- significant differences in image sizes and aspect ratios.

The classes are not perfectly balanced, but the differences in counts are not extreme enough to prevent standard training. For this reason, the main way of controlling the impact of class sizes was using macro-F1.

![Number of images in individual classes](outputs/analysis/images_per_class.png)

Classes used in the project:

`badminton`, `baseball`, `basketball`, `boxing`, `chess`, `cricket`, `fencing`, `football`, `formula1`, `gymnastics`, `hockey`, `ice_hockey`, `kabaddi`, `motogp`, `shooting`, `swimming`, `table_tennis`, `tennis`, `volleyball`, `weight_lifting`, `wrestling`, `wwe`.

## 3. Data Split and Evaluation Methodology

A reproducible, stratified data split was created and saved in `outputs/splits.csv`:

| Set | Number of images | Share |
|---|---:|---:|
| training | 8066 | about 70% |
| validation | 1728 | about 15% |
| test | 1729 | about 15% |

The training set was used to update model parameters. The validation set was used to compare configurations, observe learning curves, perform early stopping, and select the best model. The test set remained unused until model selection was complete.

For neural models, the following were recorded:

- train loss and validation loss;
- train accuracy and validation accuracy;
- train macro-F1 and validation macro-F1;
- the best checkpoint according to validation macro-F1;
- the confusion matrix;
- training and prediction time.

Models were trained with the Adam optimizer with `weight_decay` regularization. Dropout, saving the best model state, and early stopping were used to reduce overfitting and avoid basing the result on the last epoch.

### 3.1. Running Experiments

The main entry point of the project is the `main.py` file. Experiments are launched from the terminal with the command:

```powershell
python main.py [arguments]
```

Using `argparse` allows the experiment configuration to be changed without editing the source code. The full list of available arguments can be displayed with:

```powershell
python main.py --help
```

Most important arguments:

| Argument | Meaning |
|---|---|
| `--model` | model selection: kNN, MLP, CNN, advanced CNN, ResNet18, MobileNetV3, or all models |
| `--preprocessing` | selection of data without preprocessing, after preprocessing, or both variants |
| `--image-size` | size of the image passed to the model |
| `--epochs` | maximum number of training epochs |
| `--batch-size` | number of images processed at once |
| `--learning-rate` | model learning rate |
| `--dropout` | dropout regularization level |
| `--weight-decay` | strength of weight regularization |
| `--patience` | number of epochs without improvement before early stopping |
| `--evaluation-split` | selection of the validation or test set for evaluation |
| `--max-samples` | limit on the number of samples, useful for technical tests |
| `--random-seed` | random seed enabling experiment reproducibility |
| `--device` | compute device, for example `cpu` or `cuda` |

For kNN, there are also arguments specifying the number of neighbors, the weighting method, and the distance metric. Transfer learning models can be run with or without initial weights using `--pretrained` and `--no-pretrained`.

Example run of a simple CNN after preprocessing on CPU:

```powershell
python main.py --model cnn --preprocessing after --image-size 64 --epochs 15 --device cpu
```

Example run of MobileNetV3:

```powershell
python main.py --model mobilenet_v3 --preprocessing after --image-size 224 --epochs 15 --device cpu
```

Comparison of the variant without preprocessing and after preprocessing for kNN:

```powershell
python main.py --model knn --preprocessing both --image-size 64 --device cpu
```

The default evaluation set is the validation set. The argument `--evaluation-split test` should be used only after configuration selection is complete, because repeatedly using the test set to make decisions would inflate the final evaluation.

After each run, results are saved in a separate directory inside `outputs/before_preprocessing` or `outputs/after_preprocessing`. This allows experiments to be compared without overwriting earlier learning curves, confusion matrices, metrics, and checkpoints.

## 4. Image Preparation

Two main data preparation variants were compared.

### 4.1. Baseline Variant

In the baseline variant, the following were performed:

- image resizing;
- conversion to a tensor;
- no normalization;
- no augmentation.

### 4.2. Variant with Preprocessing

For the training set, the following were applied:

- `RandomResizedCrop`;
- random horizontal flip;
- random rotation up to 10 degrees;
- conversion to a tensor;
- normalization using ImageNet statistics.

Validation and test data were not augmented. They were resized, converted to tensors, and normalized. As a result, quality was measured on images that were not randomly modified.

kNN, MLP, and CNN models were compared on 64x64 images. Transfer learning models used 224x224 images, in line with the typical way of using architectures trained on ImageNet.

## 5. Model Building Process

### 5.1. Stage One: kNN as a Baseline

The first model was kNN with five neighbors, Euclidean distance, and distance-weighted voting. The 64x64 images were flattened into a single feature vector.

kNN does not require costly training and served as a simple reference point. However, its limitation is that it compares pixels without understanding object positions or local spatial relationships.

The best kNN result was obtained without preprocessing:

- accuracy: 21.88%;
- macro-F1: 19.79%.

The result confirmed that directly comparing flattened images is insufficient for diverse sports photographs.

### 5.2. Stage Two: MLP

The next step was to use a standard MLP neural network. The model consisted of an image-flattening layer, hidden layers of sizes 512 and 128, ReLU activation, and dropout.

MLP achieved, without preprocessing:

- accuracy: 28.65%;
- macro-F1: 26.32%.

This was an improvement over kNN because the network could learn non-linear relationships. The result was still low, however. Flattening an image causes the loss of explicit information about pixel adjacency, shapes, and object positions. This observation justified moving on to convolutional models.

### 5.3. Stage Three: Simple CNN

The simple CNN contains three convolutional blocks. Each block uses a convolutional layer, BatchNorm, ReLU, and MaxPool. At the end, adaptive average pooling, dropout, and a linear classifier were applied.

Results of the simple CNN:

| Variant | Accuracy | Macro-F1 |
|---|---:|---:|
| without preprocessing | 47.80% | 43.73% |
| with preprocessing | **51.50%** | **49.42%** |

The CNN clearly outperformed kNN and MLP. This confirmed that local spatial features, such as edges, player silhouettes, equipment, and field elements, are crucial for classifying sports images.

![Learning curves of the simple CNN after preprocessing](outputs/after_preprocessing/20260609_200634_426559_cnn/learning_curves.png)

The best result of the simple CNN appeared in the last, 15th epoch. Training accuracy did not exceed validation accuracy, so the model did not show typical overfitting. This suggests rather limited representational capacity or underfitting of the model.

### 5.4. Stage Four: Advanced CNN

To check whether a larger network would automatically improve the result, an advanced CNN was prepared. The model contains four larger blocks, with two convolutional layers in each block, BatchNorm, ReLU, MaxPool, and Dropout2d. The number of parameters increased from about 96.5 thousand to about 1.21 million.

Results of the advanced CNN:

| Variant | Accuracy | Macro-F1 |
|---|---:|---:|
| without preprocessing | **49.48%** | **47.17%** |
| with preprocessing | 48.90% | 46.13% |

The advanced CNN did not outperform the simple CNN after preprocessing. The experiment showed that merely increasing the number of layers and parameters does not guarantee improvement. A larger model requires appropriate tuning and a sufficient amount of data, and extra complexity can make learning harder.

### 5.5. Stage Five: Transfer Learning

The final modeling stage was the use of ResNet18 and MobileNetV3 Small with initial weights pretrained on ImageNet. The final classifiers were replaced with layers adapted to the 22 sports classes, and all layers participated in training.

Transfer learning made it possible to use general visual features learned earlier on a large image dataset. Such features include edges, textures, shapes, and object parts, which are also useful in sports images.

The best ResNet18 result was obtained without preprocessing:

- accuracy: 70.95%;
- macro-F1: 70.72%.

The best MobileNetV3 result was obtained after preprocessing:

- accuracy: 83.22%;
- macro-F1: 83.08%.

Transfer learning brought the largest quality improvement in the entire project.

## 6. Aggregate Comparison of Experiments

All results below, except for the clearly marked final test evaluation, come from the validation set.

| Model | Data variant | Accuracy | Macro-F1 | Best epoch | Parameters | Training time |
|---|---|---:|---:|---:|---:|---:|
| MobileNetV3 | after preprocessing | **83.22%** | **83.08%** | 12 | 1,540,406 | 2093.33 s |
| MobileNetV3 | without preprocessing | 79.11% | 79.01% | 4 | 1,540,406 | 195.54 s |
| ResNet18 | without preprocessing | 70.95% | 70.72% | 9 | 11,187,798 | 309.36 s |
| ResNet18 | after preprocessing | 69.91% | 69.81% | 3 | 11,187,798 | 172.80 s |
| simple CNN | after preprocessing | 51.50% | 49.42% | 15 | 96,534 | 239.60 s |
| advanced CNN | without preprocessing | 49.48% | 47.17% | 15 | 1,209,910 | 235.27 s |
| advanced CNN | after preprocessing | 48.90% | 46.13% | 15 | 1,209,910 | 270.52 s |
| simple CNN | without preprocessing | 47.80% | 43.73% | 7 | 96,534 | 141.00 s |
| MLP | without preprocessing | 28.65% | 26.32% | 12 | 6,360,470 | 205.73 s |
| kNN | without preprocessing | 21.88% | 19.79% | not applicable | not applicable | 0.03 s |
| MLP | after preprocessing | 25.17% | 18.39% | 5 | 6,360,470 | 122.05 s |
| kNN | after preprocessing | 19.27% | 17.22% | not applicable | not applicable | 0.03 s |

The results show a clear relationship between how an image is represented and classification quality. Models operating on flattened pixels achieved the weakest results. CNN significantly improved quality by using spatial structure. The largest improvement came from using previously learned features in transfer learning models.

### 6.1. Results Saved Without Preprocessing

The `outputs/before_preprocessing` directory contains the results of experiments in which images were only resized and converted to tensors. For each model, a `metrics.json` file and a confusion matrix were saved. For neural models, learning curves and the best checkpoint were also saved.

| Model | Accuracy | Macro-F1 | Learning curves | Confusion matrix | Metrics |
|---|---:|---:|---|---|---|
| MobileNetV3 | 79.11% | 79.01% | [plot](outputs/before_preprocessing/20260609_193107_675649_mobilenet_v3/learning_curves.png) | [matrix](outputs/before_preprocessing/20260609_193107_675649_mobilenet_v3/confusion_matrix.png) | [JSON](outputs/before_preprocessing/20260609_193107_675649_mobilenet_v3/metrics.json) |
| ResNet18 | 70.95% | 70.72% | [plot](outputs/before_preprocessing/20260609_194317_838716_resnet18/learning_curves.png) | [matrix](outputs/before_preprocessing/20260609_194317_838716_resnet18/confusion_matrix.png) | [JSON](outputs/before_preprocessing/20260609_194317_838716_resnet18/metrics.json) |
| advanced CNN | 49.48% | 47.17% | [plot](outputs/before_preprocessing/20260609_201308_585039_advanced_cnn/learning_curves.png) | [matrix](outputs/before_preprocessing/20260609_201308_585039_advanced_cnn/confusion_matrix.png) | [JSON](outputs/before_preprocessing/20260609_201308_585039_advanced_cnn/metrics.json) |
| simple CNN | 47.80% | 43.73% | [plot](outputs/before_preprocessing/20260609_200410_044201_cnn/learning_curves.png) | [matrix](outputs/before_preprocessing/20260609_200410_044201_cnn/confusion_matrix.png) | [JSON](outputs/before_preprocessing/20260609_200410_044201_cnn/metrics.json) |
| MLP | 28.65% | 26.32% | [plot](outputs/before_preprocessing/20260609_195818_093677_mlp/learning_curves.png) | [matrix](outputs/before_preprocessing/20260609_195818_093677_mlp/confusion_matrix.png) | [JSON](outputs/before_preprocessing/20260609_195818_093677_mlp/metrics.json) |
| kNN | 21.88% | 19.79% | not applicable | [matrix](outputs/before_preprocessing/20260609_195635_575611_knn/confusion_matrix.png) | [JSON](outputs/before_preprocessing/20260609_195635_575611_knn/metrics.json) |

In this variant, MobileNetV3 achieved the best result. ResNet18 also clearly outperformed models trained from scratch. Among models without transfer learning, the advanced CNN achieved the best result, although its advantage over the simple CNN was small.

### 6.2. Results Saved After Preprocessing

The `outputs/after_preprocessing` directory contains the results of models trained with augmentation and normalization. Validation data were not augmented, so the saved metrics allow model generalization abilities to be compared.

| Model | Accuracy | Macro-F1 | Learning curves | Confusion matrix | Metrics |
|---|---:|---:|---|---|---|
| MobileNetV3 | **83.22%** | **83.08%** | [plot](outputs/after_preprocessing/20260610_094723_042337_mobilenet_v3/learning_curves.png) | [matrix](outputs/after_preprocessing/20260610_094723_042337_mobilenet_v3/confusion_matrix.png) | [JSON](outputs/after_preprocessing/20260610_094723_042337_mobilenet_v3/metrics.json) |
| ResNet18 | 69.91% | 69.81% | [plot](outputs/after_preprocessing/20260609_194832_012375_resnet18/learning_curves.png) | [matrix](outputs/after_preprocessing/20260609_194832_012375_resnet18/confusion_matrix.png) | [JSON](outputs/after_preprocessing/20260609_194832_012375_resnet18/metrics.json) |
| simple CNN | 51.50% | 49.42% | [plot](outputs/after_preprocessing/20260609_200634_426559_cnn/learning_curves.png) | [matrix](outputs/after_preprocessing/20260609_200634_426559_cnn/confusion_matrix.png) | [JSON](outputs/after_preprocessing/20260609_200634_426559_cnn/metrics.json) |
| advanced CNN | 48.90% | 46.13% | [plot](outputs/after_preprocessing/20260609_201707_041947_advanced_cnn/learning_curves.png) | [matrix](outputs/after_preprocessing/20260609_201707_041947_advanced_cnn/confusion_matrix.png) | [JSON](outputs/after_preprocessing/20260609_201707_041947_advanced_cnn/metrics.json) |
| MLP | 25.17% | 18.39% | [plot](outputs/after_preprocessing/20260609_200147_164269_mlp/learning_curves.png) | [matrix](outputs/after_preprocessing/20260609_200147_164269_mlp/confusion_matrix.png) | [JSON](outputs/after_preprocessing/20260609_200147_164269_mlp/metrics.json) |
| kNN | 19.27% | 17.22% | not applicable | [matrix](outputs/after_preprocessing/20260609_195652_302929_knn/confusion_matrix.png) | [JSON](outputs/after_preprocessing/20260609_195652_302929_knn/metrics.json) |

After preprocessing, MobileNetV3 again achieved the best result. The simple CNN outperformed the advanced CNN, which indicates that augmentation was particularly beneficial for the simpler architecture. kNN and MLP results worsened because models operating on flattened pixels handle changes in image position, cropping, and orientation less well.

## 7. Impact of Preprocessing

| Model | Accuracy change | Macro-F1 change |
|---|---:|---:|
| MobileNetV3 | **+4.11 pp** | **+4.08 pp** |
| ResNet18 | -1.04 pp | -0.92 pp |
| simple CNN | **+3.70 pp** | **+5.69 pp** |
| advanced CNN | -0.58 pp | -1.03 pp |
| MLP | -3.47 pp | -7.93 pp |
| kNN | -2.60 pp | -2.57 pp |

Preprocessing did not improve every model. The simple CNN benefited most, with its macro-F1 increasing by 5.69 percentage points. The tuned MobileNetV3 after preprocessing achieved a macro-F1 higher by 4.08 percentage points compared with the earlier variant without preprocessing. This difference includes both the impact of preprocessing and the changed training parameters.

For kNN and MLP, random image modifications made it harder to compare flattened pixels. These models lack mechanisms providing resilience to shifts, rotations, or cropping.

For ResNet18, preprocessing did not improve final quality, but it reduced the difference between training and validation accuracy from 22.62 to 4.33 percentage points. This means that augmentation reduced overfitting, although the configuration used did not translate into a better validation result.

## 8. Selection of the Best Model

The currently best-trained model in the project is MobileNetV3 Small
from experiment `20260610_094723_042337_mobilenet_v3`. Its checkpoint was
saved in the file:

`outputs/after_preprocessing/20260610_094723_042337_mobilenet_v3/model.pt`

The model uses RGB input of size 224x224 and initial weights
pretrained on the ImageNet dataset. During training, all model layers
participated in weight updates. For training data, random
cropping, horizontal flipping, rotation, and normalization were applied. Validation used
only scaling and normalization.

| Configuration element | Value |
|---|---:|
| maximum number of epochs | 30 |
| completed epochs | 19 |
| best epoch | 12 |
| learning rate | 0.0003 |
| dropout | 0.4 |
| weight decay | 0.001 |
| early stopping patience | 7 |
| input size | 224x224 |
| number of trained parameters | 1,540,406 |
| training time | 2093.33 s |

| Set | Accuracy | Macro-F1 |
|---|---:|---:|
| training at best epoch | 96.14% | 96.13% |
| validation | **83.22%** | **83.08%** |
| test, comparative evaluation | **84.90%** | **84.72%** |

The difference between training and validation accuracy at the best epoch
was 12.93 percentage points. This indicates partial overfitting;
however, the model still achieved the highest validation result among all
tested architectures. The same checkpoint was used for the final
evaluation saved in the `outputs/final_test/mobilenet_v3_after` directory.

Related experiment artifacts:

- [model checkpoint](outputs/after_preprocessing/20260610_094723_042337_mobilenet_v3/model.pt);
- [validation metrics](outputs/after_preprocessing/20260610_094723_042337_mobilenet_v3/metrics.json);
- [learning curves](outputs/after_preprocessing/20260610_094723_042337_mobilenet_v3/learning_curves.png);
- [validation confusion matrix](outputs/after_preprocessing/20260610_094723_042337_mobilenet_v3/confusion_matrix.png);
- [test metrics](outputs/final_test/mobilenet_v3_after/metrics.json);
- [test confusion matrix](outputs/final_test/mobilenet_v3_after/confusion_matrix.png).

MobileNetV3 after preprocessing was selected as the best model and then tuned by reducing the learning rate to `0.0003`, increasing dropout to `0.4`, increasing weight decay to `0.001`, and extending the maximum training to 30 epochs with early stopping. The tuned model achieved a validation macro-F1 of 83.08%. The result was higher than the best ResNet18 by 12.36 percentage points of macro-F1 and higher than the best simple CNN by 33.67 percentage points.

![Learning curves of MobileNetV3 after preprocessing](outputs/after_preprocessing/20260610_094723_042337_mobilenet_v3/learning_curves.png)

The best checkpoint comes from epoch 12. In that epoch, training accuracy was 96.14% and validation accuracy was 83.22%. The difference of 12.93 percentage points indicates partial overfitting, but the validation result remained clearly the best.

MobileNetV3 performed best for several reasons:

- it used visual features learned earlier on ImageNet;
- it preserved the spatial structure of the image;
- it used 224x224 input containing more detail than 64x64 images;
- its architecture is efficient and contains about 1.54 million trained parameters;
- preprocessing and augmentation increased resilience to differences in cropping, orientation, and object positions.

MobileNetV3 achieved a better result than the much larger ResNet18, which has about 11.19 million parameters. This shows that matching the architecture and training process was more important than the number of parameters alone.

## 9. Final Evaluation on the Test Set

The first version of MobileNetV3 had previously been evaluated on the test set. After further tuning on the validation set, the tuned checkpoint was evaluated on the same test set for comparison. For this reason, the new test result should be treated as a comparative result rather than a completely independent evaluation.

| Set | Number of images | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| validation | 1728 | 83.22% | 83.08% |
| test | 1729 | **84.90%** | **84.72%** |

The model correctly classified 1468 of 1729 test images. The test result is higher than the validation result by 1.69 percentage points of accuracy and 1.64 percentage points of macro-F1. Compared with the previous MobileNetV3, the new model improved test accuracy by 2.14 percentage points and test macro-F1 by 1.82 percentage points.

![Final confusion matrix of MobileNetV3](outputs/final_test/mobilenet_v3_after/confusion_matrix.png)

Best classes by F1:

| Class | F1 |
|---|---:|
| swimming | 94.94% |
| motogp | 94.27% |
| ice_hockey | 92.68% |
| formula1 | 90.06% |
| cricket | 89.17% |

Most difficult classes by F1:

| Class | F1 |
|---|---:|
| shooting | 73.97% |
| weight_lifting | 78.13% |
| fencing | 79.17% |
| gymnastics | 79.56% |
| chess | 80.99% |

## 10. Analysis of Misclassifications

Most frequent confusion directions of MobileNetV3 on the test set:

| True class | Predicted class | Number of errors |
|---|---|---:|
| table_tennis | gymnastics | 6 |
| wrestling | volleyball | 6 |
| baseball | shooting | 5 |
| fencing | volleyball | 5 |
| fencing | weight_lifting | 4 |

### Football Classified as Cricket

![Football classified as cricket](data/football/00000451.jpg)

Both disciplines often depict a large green surface, a group of players, and a wide shot of the field. With limited visibility of the ball or characteristic equipment, the model may base its decision mainly on the background and arrangement of figures.

### Badminton Classified as Tennis

![Badminton classified as tennis](data/badminton/00000306.jpg)

Both classes contain a racket, a net, and a similar player position during a stroke. If the shuttlecock is small or not visible, the dominant image features may resemble tennis more closely.

### Boxing Classified as WWE

![Boxing classified as WWE](data/boxing/00000670.jpg)

Photos of both classes often show two competitors in a ring, ropes, and an audience. The model may have difficulty distinguishing the disciplines if gloves, clothing, or the characteristic type of grip are not clearly visible.

### MotoGP Classified as Formula 1

![MotoGP classified as Formula 1](data/motogp/00000093.jpg)

Both classes use a race track, asphalt, barriers, and dynamic shots. With a small or blurred vehicle, the background may have a greater influence on the prediction than its exact type.

The error analysis shows that the model does not base its decisions solely on the name of the main object. Context, background, player positions, and visible equipment are also important. The most frequent errors are therefore mostly visually logical.

## 11. Final Conclusions

The project showed a gradual improvement in classification quality as the way images were represented changed. kNN provided a simple baseline but did not use spatial structure. MLP learned more complex relationships, but flattening the image still limited its capabilities. A simple CNN brought a significant improvement by learning local features, while merely increasing CNN complexity did not guarantee a better result.

The largest improvement was provided by transfer learning. The tuned MobileNetV3 after preprocessing achieved 83.22% accuracy and 83.08% macro-F1 on the validation set. The comparative evaluation on the test set gave 84.90% accuracy and 84.72% macro-F1.

Preprocessing proved particularly useful for the simple CNN and MobileNetV3, but it did not improve all models. This result shows that the way data are prepared should be evaluated together with the specific architecture.

Ultimately, the best result did not come solely from a larger number of parameters. The key factors were: using features learned on a large image dataset, preserving spatial information, appropriate input resolution, preprocessing, and controlling the training process on the validation set.

When interpreting the results, the possibility of small deviations should be taken into account. The dataset contains diverse photographs with different aspect ratios, quality, and framing. In addition, normalization and augmentation were tested together as one preprocessing variant, so the impact of each of these operations cannot be determined unambiguously on its own. This does not change the main conclusions of the comparison, but it may affect the exact values of the obtained metrics.
