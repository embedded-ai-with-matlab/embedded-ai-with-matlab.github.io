# Tutorial: Use a PyTorch Model in MATLAB and Run It on a Raspberry Pi 5

![Workflow of the tutorial](images/workflow.png)

You take an image classifier that was built and trained in PyTorch (MNASNet 1.0, trained on the 1,000 ImageNet classes), bring it into MATLAB with one function call, and use it on 500 photos. Then you generate C++ code from the same network, copy it to a Raspberry Pi 5, build it there, and run it. **No Python is installed or run at any step.**

> [!NOTE]
> **Requirements**
> - MATLAB R2026b (R2025a or later should work) with Deep Learning Toolbox, Image Processing Toolbox, MATLAB Coder, and Embedded Coder.
> - Three add-ons from the Add-On Explorer: **Deep Learning Toolbox Converter for PyTorch Models**, **MATLAB Coder Interface for Deep Learning**, and **Deep Learning Toolbox Model for ResNet-50 Network** (only to get the list of ImageNet class names).
> - For Step 8: a Raspberry Pi 5 with Raspberry Pi OS (64-bit) on the same network as your computer, with SSH turned on. The standard image already has the `g++` compiler. Steps 1 to 7 need no hardware.
> - About 600 MB of free disk space for the photos (the zip file and the unzipped folder).

> [!NOTE]
> **Data and model.** The photos are the *Natural Images* data set from Kaggle (6,899 photos, 8 categories). Download it from [kaggle.com/datasets/prasunroy/natural-images](https://www.kaggle.com/datasets/prasunroy/natural-images), unzip it, and put the folder `natural_images` in `data/raw`. The photos are not stored in this repository. The model file `mnasnet1_0.pt` is downloaded from MathWorks by the Live Script. Check the terms of the data set and of the model before you use them for anything beyond learning.

| File or folder | What it is |
|---|---|
| `PyTorch_MNASNet_Tutorial.m` | The tutorial, one interactive Live Script. Open it in MATLAB and run it section by section. The controls in Steps 4 and 6 re-run their section as you move them |
| `mnasnetPredict.m` | The entry-point function for code generation: one prepared photo in, 1,000 class scores out |
| `helpers/preprocessImage.m` | Prepares a photo for the network: resize, center crop, normalize |
| `helpers/loadImageNetClasses.m` | The 1,000 ImageNet class names, taken from MATLAB's ResNet-50 package |
| `helpers/makeWorkflowFigure.m`, `makeArchitectureFigure.m`, `makeResultFigures.m` | Draw the figures of the written tutorial |
| `pi/main.cpp` | The small test program that runs on the Pi: reads the images, calls the generated function, times it, and writes the scores |
| `tutorial.html`, `PyTorch-MNASNet-Tutorial.pdf` | The full write-up with the results of one complete run |

The Live Script saves the selected photos, the results table, and the network in `data/` and `models/`, and the generated C++ code in `codegen/lib_cpp`.

## Reference results

From one reference run on MATLAB R2026b, an Apple-silicon Mac (CPU only), and a Raspberry Pi 5 with 8 GB of memory.

| Quantity | Result |
|---|---|
| Model | MNASNet 1.0 from PyTorch, 4,402,272 parameters, 156 layers (all standard MATLAB layers) |
| Import | one call to `importNetworkFromPyTorch`, 53 seconds |
| Check on `peppers.png` | bell pepper, 99.6% |
| Photos | 500 (62 or 63 from each of 8 categories) |
| Time per photo in MATLAB on the Mac (network only) | median 6.0 ms, mean 7.0 ms |
| Generated code | plain C++, 21.8 MB including the weights |
| Build on the Pi with `g++` | 5 seconds |
| Raspberry Pi versus MATLAB | same top-1 class for 20 of 20 photos, scores within 0.000025 |
| Time per photo on the Pi 5 (network only) | median 111 ms (84 to 113 ms) |
| Peak memory of the program on the Pi | 37 MB |

## What was run and what was not

- **Run:** the whole Live Script from the photos to the Raspberry Pi 5, twice in full, and in parts while building the tutorial.
- **No accuracy figure.** The model has 1,000 classes and the photos have 8 categories, so we show what the model says for each category instead. Airplanes, cars, cats, and motorbikes get sensible answers. *Person* does not (ImageNet has no such class).
- **No comparison with PyTorch.** We never ran PyTorch, so the outputs are not compared number by number with the original. The checks are the peppers photo, the sensible answers, and that the expanded network and the Pi agree with the imported network.
- **The Pi ran 20 of the 500 photos**, received them already prepared (the resizing and normalizing are done in MATLAB), and the times are for the network call only.
- **The generated code is plain C++ without a performance library.** The ARM Compute Library was not tried.
- **A test harness that did not work.** MATLAB's processor-in-the-loop test (`VerificationMode="PIL"`) built the code and started it on the Pi, but the program ended before MATLAB could talk to it, and we did not find the cause. The tutorial copies, builds, and runs the code directly.
