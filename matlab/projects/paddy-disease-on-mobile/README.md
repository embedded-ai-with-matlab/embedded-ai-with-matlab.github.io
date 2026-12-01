# Lab 3: Classifying Rice Leaf Diseases on a Mobile Phone

![Workflow of the tutorial](images/workflow.png)

You take a photo of a rice (paddy) plant with the phone camera, or pick one from the photo library, and an app tells which of 10 classes it is: 9 diseases or healthy ("normal"). You fine-tune a pretrained MobileNet-v2 in MATLAB, generate C++ code for it with MATLAB Coder, and run it in a mobile phone app. The reference app is built for the iPhone (iOS); the same generated C++ code can also be used in an Android app. The network runs on the phone, with no MATLAB, no internet connection, and no server.

> [!NOTE]
> **Requirements**
> - MATLAB R2026b with Deep Learning Toolbox, Statistics and Machine Learning Toolbox, MATLAB Coder, and MATLAB Coder Interface for Deep Learning
> - Deep Learning Toolbox Model for MobileNet-v2 Network (support package, from the Add-On Explorer)
> - A Mac with Xcode (the reference run used Xcode 27.2), an iPhone with **Developer Mode** turned on, and a free Apple ID (a free account installs an app that expires after 7 days)
> - A computer with several CPU cores. No GPU is needed; none was used.
> - About 5 GB of free disk space for the photos and the prepared data

> [!WARNING]
> **Data license.** The photos come from the Paddy Doctor data set (10,407 photos, 10 classes). Its page offers no license, so the photos are not in this folder, and this folder is not published. Download the training data from Kaggle ([paddy-disease-classification](https://www.kaggle.com/competitions/paddy-disease-classification)) into `data/raw/paddy-disease-classification` and check the terms of use first.

| Part | Script or folder | What it does |
|---|---|---|
| 1 | `Part1_PrepareData.m` | Read the labels, resize the photos to 224 × 168, and split them 70 / 15 / 15 |
| 2 | `Part2_TrainMobileNet.m` | Fine-tune MobileNet-v2 with augmentation, test it, look at the errors (confusion chart, Grad-CAM), and save everything |
| 3 | `Part3_GenerateCode.m` | Generate C++ code for the function that reads a photo, and verify it against MATLAB |
| 4 | `iosApp/` | The Xcode project: the generated code, an Objective-C++ wrapper, and a SwiftUI app |
| 5 | (Xcode) | Sign the app with a free Apple ID, install it on the iPhone, and compare it with MATLAB |

Run the scripts in order. Each script saves what the next one needs in `data/` and `models/`, every figure in `images/`, and a log in `logs/`. `tutorial.html` is the full write-up. `appTestPhotos/` has one example photo of each class and the answers of MATLAB (`expected.csv`).

## Reference results

From one reference run on MATLAB R2026b, an Apple-silicon Mac (CPU only), and an iPhone 17 Pro. The split is random.

| Quantity | Result |
|---|---|
| Test accuracy (1,559 test photos) | 92.7% |
| Macro F1 / top-3 accuracy | 91.6% / 98.9% |
| Recall per class | 83% (bacterial leaf blight) to 98% (dead heart) |
| Parameters / memory (single precision) | 2.25 million / 8.6 MB |
| Training time (10 epochs) | 50 minutes |
| Whole function on 300 full-size test photos (MATLAB) | 94.3% |
| MATLAB vs. generated code (MEX) | same class for 100% of photos, probabilities within 1.1e-5 |
| Generated C++ source | 25 files, 35 MB (almost all of it is the weights) |
| The iPhone app, with the network inside | 9.8 MB |
| Time per photo on the iPhone 17 Pro (3 photos, generated code) | 109–122 ms |

## What was run and what was not

- **The split is random.** Photos of the same rice variety and plant age look alike, and a random split puts similar photos in the training and test sets. Expect a lower accuracy in a new field.
- **Measured on the phone, but only a little:** three screenshots show 109–122 ms per photo for the generated code on the iPhone 17 Pro, and confidences close to MATLAB's for the same example photos. **Not measured:** the accuracy of the app on photos taken with the iPhone camera. The app was installed and run on an iPhone 17 Pro, and it classifies photos from the library, the ten example photos, and the camera.
- **Android:** the app was built and run for iOS only. An Android app that uses the same generated C++ is described in the tutorial but was not built or tested.
- **Not applied:** pruning and int8 quantization. The network is used in single precision.
- **No "not a plant" class:** a photo of anything else still gets one of the ten labels.
- **Generated code license:** the generated files carry a header with the license of the MATLAB that produced them. With an academic license the header says that the code is for teaching and academic research only.
- The figure code of the scripts was changed after the reference run (light figures, labels without underscores). The figures in `images/` were redrawn from the saved results; the scripts themselves were not run again after that change.
