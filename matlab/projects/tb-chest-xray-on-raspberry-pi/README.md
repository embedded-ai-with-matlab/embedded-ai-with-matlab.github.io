# Tutorial: Screening Chest X-rays for Tuberculosis on a Raspberry Pi 5 with Simulink

![Workflow of the tutorial](images/workflow.png)

You train a small convolutional neural network in MATLAB that tells a normal chest X-ray from one that shows tuberculosis (TB), put it in a Simulink model, and run that model on a Raspberry Pi 5. You build the model from a MATLAB script and press **Monitor & Tune**. Simulink generates the C++ code, copies it to the Pi, builds it there, and starts it. The Pi classifies one X-ray after another, switches its LED when it sees TB, and sends the results back to a display in Simulink. You write no C++ yourself.

> [!WARNING]
> **A teaching example, not a medical device.** The network was trained on a public data set and has never been tested on patients or on images from another hospital. Do not use it to make decisions about anyone's health. The split is random, so the numbers are optimistic.

> [!NOTE]
> **Requirements**
> - MATLAB R2026b (R2025a or later should work) with Deep Learning Toolbox, Statistics and Machine Learning Toolbox, Simulink, Simulink Coder, Embedded Coder, MATLAB Coder, and the Raspberry Pi Blockset. Image Processing Toolbox is **not** needed.
> - A Raspberry Pi 5 with Raspberry Pi OS (64-bit) on the same network as your computer, with SSH turned on. No camera is needed.
> - About 1 GB of free disk space for the X-rays

> [!NOTE]
> **Data.** The *Tuberculosis (TB) Chest X-ray Database* from Kaggle (3,500 normal and 700 TB X-rays). Download it from [kaggle.com/datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset](https://www.kaggle.com/datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset), unzip it, and put the folder `TB_Chest_Radiography_Database` in `data/raw`. Cite: T. Rahman et al., *Reliable Tuberculosis Detection using Chest X-ray with Deep Learning, Segmentation and Visualization*, IEEE Access 8, 2020. The data set's license is not stated on the Kaggle page, so the images are not stored in this repository.

| File or folder | What it is |
|---|---|
| `TB_Xray_Tutorial.m` | The tutorial, one interactive Live Script. Open it in MATLAB and run it section by section. Sliders in Steps 2, 4, and 5 re-run their section as you move them |
| `helpers/buildTBModel.m` | Builds the Simulink model `TBClassifier` (every block and wire) and sets it up for the Raspberry Pi 5 |
| `helpers/makeWorkflowFigure.m`, `helpers/makeResultFigures.m`, `helpers/plotImageNetworkArchitecture.m` | Draw the figures of the written tutorial, including the layer diagram of the network |
| `tutorial.html`, `TB-Xray-Tutorial.pdf` | The full write-up with the results of one complete run |

The Live Script saves the prepared X-rays in `data/`, the network in `models/`, and the Simulink model and its generated code in the tutorial folder.

## Reference results

From one reference run on MATLAB R2026b, an Apple-silicon Mac (CPU only), and a Raspberry Pi 5 with 8 GB of memory.

| Quantity | Result |
|---|---|
| X-rays | 4,200 (3,500 normal, 700 TB), reduced to 128 × 128 gray |
| Split (random, same share of TB) | 2,940 train, 630 validation, 630 test |
| Network | 4 convolution blocks, 97,890 parameters (about 0.4 MB) |
| Test accuracy / TB recall / TB precision | 99.5% / 98.1% (103 of 105) / 99.0% (103 of 104) |
| Test errors | 2 TB X-rays missed, 1 normal X-ray flagged |
| Same-source check (NLM X-rays only, 123 test images) | 2 errors |
| Training time (20 epochs, Mac CPU) | about 4 minutes |
| Simulink simulation versus MATLAB | same answer for 40 of 40 demo X-rays, scores within 2.8e-7 |
| Raspberry Pi versus MATLAB | same answer for the 20 images sent back, scores within 0.00003 percentage points |
| First deployment (build on the Pi and start) | 85 seconds |
| Time per X-ray on the Pi 5 | median 47.1 ms (44.4 to 47.3 ms, 121 steps) |

## What was run and what was not

- **Run:** the whole Live Script, from the data to the Raspberry Pi 5, in one go, and again in parts while building the tutorial.
- **The Pi classified stored X-rays.** The model carries 40 test X-rays (20 normal, 20 TB). No X-ray machine, scanner, or camera was used, and the accuracy on new images was not measured.
- **External mode sends every second step** to your computer, so the Pi-versus-MATLAB check covers 20 of the 40 images. The other 20 are checked in the simulation.
- **The LED** was checked by reading the Pi's LED state file while the model ran. It matched the answers 97.3% of the time (68% for the opposite pattern). It was not filmed.
- **The accuracy is optimistic.** The split is random, the two classes come from different sources, 392 of the 700 TB images carry a color tint, some images have white boxes painted over them, and three TB images appear twice. We convert to gray but leave the rest as it is. A real study would split by patient or hospital.
- **Retraining gives slightly different numbers.** With 105 TB test images, one image changes the recall by about one percentage point.
