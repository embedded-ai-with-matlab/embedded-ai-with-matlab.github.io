# Tutorial: Recognizing Voice Commands on Any Device

![Workflow of the tutorial](images/workflow.png)

You say one of ten words (yes, no, up, down, left, right, on, off, stop, go) and a small program tells which word it heard, how sure it is, and how long it took. You train a small convolutional neural network in MATLAB on log-mel spectrograms of the Speech Commands data set, generate C++ code for the whole recognition (spectrogram and network) with MATLAB Coder, and build that code into a small program with a plain C++ compiler. The generated code uses no library and no hardware-specific function, so the same files run on a Mac, a Linux PC, a Raspberry Pi, and in a phone app. The network runs on the device, with no MATLAB, no internet connection, and no server.

> [!NOTE]
> **Requirements**
> - MATLAB R2026b with Deep Learning Toolbox, Statistics and Machine Learning Toolbox, MATLAB Coder, and MATLAB Coder Interface for Deep Learning. Audio Toolbox is **not** needed.
> - A C++ compiler (`g++` or `clang++`) and `make`
> - A computer with several CPU cores. No GPU is needed; none was used.
> - About 3 GB of free disk space for the data set and the prepared data

> [!NOTE]
> **Data license.** The clips come from the Speech Commands data set v0.01 (64,727 one-second clips), licensed under CC BY 4.0. Download [speech_commands_v0.01.tar.gz](https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.01.tar.gz) and unpack it into `data/raw`. Cite: P. Warden, *Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition*, 2018 (arXiv:1804.03209).

| Part | Script or folder | What it does |
|---|---|---|
| 1 | `Part1_PrepareData.m` | Choose the 12 classes, split the clips with the official lists, add a silence class, and compute a 49 × 40 log-mel spectrogram of every clip |
| 2 | `Part2_TrainAndTest.m` | Train the small CNN with augmentation, test it, and save the confusion chart and the results |
| 3 | `Part3_GenerateCode.m` | Generate C++ code for the function from sound to word, verify it against MATLAB, and save test clips |
| 4 | `deploy/` | `main.cpp` and a `Makefile` that build the generated code into a program, run on a computer |

Run the scripts in order. Each script saves what the next one needs in `data/` and `models/`, every figure in `images/`, and a log in `logs/`. `tutorial.html` is the full write-up. `testClips/` has 11 test clips (one per word and one unknown) and the answers of MATLAB (`expected.csv`).

## Reference results

From one reference run on MATLAB R2026b and an Apple-silicon Mac (CPU only).

| Quantity | Result |
|---|---|
| Test accuracy (3,081 clips of speakers not in training) | 91.1% |
| Macro F1 | 91.4% |
| Recall per class | 81% (go) to 100% (silence) |
| Parameters / memory (single precision) | 56,844 / 222 KB |
| Training time (20 epochs) | 4.7 minutes |
| Whole function on 300 test clips (MATLAB, without silence) | 87.7% |
| MATLAB vs. generated code (MEX) | same class for 100% of clips, probabilities within 2.1e-6 |
| Generated C++ source | 30 files, 1.06 MB |
| The program built with `g++` | 304 KB |
| Time per clip, program on one core of the Mac | 2.0 to 5.7 ms (11 runs, first call of each) |

## What was run and what was not

- **Run:** steps 1 to 6 on an Apple-silicon Mac. The program gives the same word as MATLAB for all 11 test clips, including one real mistake (*go* is heard as *unknown*).
- **Not run:** a Raspberry Pi or any other board, and a microphone. The time per clip on a board and the accuracy with a microphone are not measured. The commands in Step 7 of the tutorial are not tested.
- **The test clips are clean recordings.** A microphone in a room with noise gives a lower accuracy.
- **Unknown and silence:** the number of unknown clips in each set is about twice that of a command, and the silence clips are cut from six noise recordings. The accuracy depends on this mix.
- **Generated code license:** the generated files carry a header with the license of the MATLAB that produced them. With an academic license the header says that the code is for teaching and academic research only.
