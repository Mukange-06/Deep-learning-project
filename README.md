# \# Facial Emotion Recognition with Deep Learning and Computer Vision

# 

# Classifies a face image into \*\*7 emotions\*\* (angry, disgust, fear, happy, neutral, sad, surprise) with convolutional neural networks trained on the FER2013 dataset, and runs the trained model in \*\*real time on a webcam\*\* (OpenCV finds the face, the network predicts the emotion).

# 

# The project contains three models:

# 

# | Model | Notebook | Parameters | Test accuracy |

# |---|---|---|---|

# | \*\*Model 1\*\* - VGG-style CNN built from scratch | `train\_emotion\_model1.ipynb` | 4,960,199 (4.96 M) | \*\*62.50 %\*\* |

# | \*\*Model 2\*\* - MobileNetV2 transfer learning (ImageNet, 2-phase fine-tuning) | `train\_emotion\_model1.ipynb` | 2,588,743 (2.59 M) | \*\*61.19 %\*\* |

# | \*\*Model 3 (improved)\*\* - ResNet-18-style network, flip test-time augmentation, optional ensemble | `train\_emotion\_model\_v2.ipynb` | 11,180,871 (11.2 M) | \*fill in after training: \_\_\_\_ %\* |

# 

# > Models 1 and 2 used the test set for choosing the best checkpoint, so their numbers are slightly optimistic. Model 3 uses a separate train / validation / test split and touches the test set only once, at the end.

# 

# \---

# 

# \## Contents

# 

# 1\. \[Project files](#1-project-files)

# 2\. \[Setup](#2-setup)

# 3\. \[Dataset (Kaggle) and how to load it](#3-dataset-kaggle-and-how-to-load-it)

# 4\. \[Run Model 1 and Model 2 (original notebook)](#4-run-model-1-and-model-2-original-notebook)

# 5\. \[Run the improved model (Model 3)](#5-run-the-improved-model-model-3)

# 6\. \[Real-time emotion detection with the camera](#6-real-time-emotion-detection-with-the-camera)

# 7\. \[Comparison with published research](#7-comparison-with-published-research)

# 8\. \[Troubleshooting](#8-troubleshooting)

# 9\. \[Limitations](#9-limitations)

# 

# \---

# 

# \## 1. Project files

# 

# ```

# README.md                      this file

# requirements.txt               Python packages for running the scripts locally

# prepare\_dataset.py             builds fer2013\_clean.zip from the Kaggle download

# train\_emotion\_model1.ipynb     Model 1 (CNN, 62.50 %) and Model 2 (MobileNetV2, 61.19 %)

# train\_emotion\_model\_v2.ipynb   improved model (ResNet-18 style) + ensemble + webcam cells

# realtime\_emotion.py            real-time webcam emotion detection on your laptop

# ```

# 

# Files created by training (not stored in Git, they can be large):

# 

# ```

# emotion\_model\_cnn\_backup.h5    Model 1 (saved automatically when Model 2 starts)

# emotion\_model.h5               Model 2 (MobileNetV2)

# emotion\_resnet\_seed42.keras    Model 3, main model (float32, ready for the webcam)

# emotion\_resnet\_seed1.keras     optional extra ensemble members

# emotion\_resnet\_seed2.keras

# ```

# 

# \---

# 

# \## 2. Setup

# 

# \### Option A - Google Colab (recommended for training, free GPU)

# 

# 1\. Open the notebook in Colab (upload it, or open it from GitHub).

# 2\. \*\*Runtime -> Change runtime type -> T4 GPU.\*\*

# 3\. Upload `fer2013\_clean.zip` (see section 3) to `/content/` using the file panel on the left.

# 

# \### Option B - your own computer

# 

# Python 3.10 - 3.12 is recommended.

# 

# Windows:

# 

# ```

# py -m venv .venv

# .venv\\Scripts\\activate

# pip install -r requirements.txt

# ```

# 

# macOS / Linux:

# 

# ```

# python3 -m venv .venv

# source .venv/bin/activate

# pip install -r requirements.txt

# ```

# 

# Training on a laptop CPU is very slow. Train in Colab, then download the model files and run the webcam script locally (section 6).

# 

# \---

# 

# \## 3. Dataset (Kaggle) and how to load it

# 

# \### 3.1 Download FER2013 from Kaggle

# 

# FER2013 contains 35,887 grayscale face images of 48 x 48 pixels in 7 classes.

# 

# \* \*\*Image-folder version (used in this project):\*\* https://www.kaggle.com/datasets/msambare/fer2013

# \* \*\*Original competition page (CSV version, "Challenges in Representation Learning: Facial Expression Recognition Challenge"):\*\* https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data

# 

# You need a free Kaggle account. Either click \*\*Download\*\* on the dataset page, or use the Kaggle command line tool:

# 

# ```

# pip install kaggle

# kaggle datasets download -d msambare/fer2013

# ```

# 

# (The command line tool needs your API token in `\~/.kaggle/kaggle.json`; create it under Kaggle -> Settings -> API.)

# 

# Unzip it so that you have this layout:

# 

# ```

# fer2013/

# &#x20; train/  angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/    (jpg images)

# &#x20; test/   angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/

# ```

# 

# Class numbers used everywhere in this project:

# 

# | 0 | 1 | 2 | 3 | 4 | 5 | 6 |

# |---|---|---|---|---|---|---|

# | angry | disgust | fear | happy | neutral | sad | surprise |

# 

# \### 3.2 Build `fer2013\_clean.zip`

# 

# The notebooks load one file, `fer2013\_clean.zip`, that contains `train.npz`, `val.npz`, `test.npz` (arrays `X` = images, `y` = labels) and `manifest\_clean.csv`. Create it with the helper script:

# 

# ```

# python prepare\_dataset.py --src path/to/fer2013 --out fer2013\_clean.zip

# ```

# 

# The script

# 

# \* reads every image as 48 x 48 grayscale,

# \* removes exact duplicate images, including images that appear in both train and test (they would inflate the test accuracy),

# \* splits `train` into train + validation (stratified, 12 % validation; change with `--val-frac`),

# \* prints the number of images per class and split.

# 

# Add `--dedupe-dhash` to also remove near-identical images (stricter cleaning). If you already have your own `fer2013\_clean.zip` with the same four files inside, you can use it directly.

# 

# \### 3.3 Load the dataset in the notebook

# 

# Upload `fer2013\_clean.zip` to Colab (`/content/fer2013\_clean.zip`). Both notebooks read it from the variable `CSV\_PATH`:

# 

# ```python

# CSV\_PATH = "/content/fer2013\_clean.zip"

# ```

# 

# Change this path if you store the zip somewhere else (for example in Google Drive after `drive.mount('/content/drive')`). The loading cell reads the three splits, scales the pixels to 0 - 1 and reshapes them to `(N, 48, 48, 1)`. Check that the printed shapes and class counts look right before training.

# 

# \---

# 

# \## 4. Run Model 1 and Model 2 (original notebook)

# 

# Open `train\_emotion\_model1.ipynb`. Run the cells \*\*from top to bottom\*\*; the cells are identified by a comment or line they contain (use the notebook search if needed).

# 

# \### Common cells (run first, once)

# 

# | Cell (look for) | What it does |

# |---|---|

# | `# 1. Imports` | imports TensorFlow, pandas, etc. |

# | `# 2. Load the CSV` | reads `manifest\_clean.csv` from the zip (set `CSV\_PATH` first) |

# | `# 4. Load train, val, and test arrays` | loads and normalises all images (48 x 48 x 1, 0 - 1) |

# | `# 5. Preview a few samples` | shows sample faces to confirm the data is correct |

# | `# 6. Train/test split` | random 80 / 20 split (27,177 train / 6,795 test) |

# 

# \### Model 1 - VGG-style CNN (4.96 M parameters, 62.50 %)

# 

# 1\. Run the cell that contains the line `L2 = regularizers.l2(1e-4)`. It builds the network and prints `model.summary()`.

# &#x20;  Architecture: data augmentation (flip, rotation, zoom, translation) -> 4 blocks of two 3x3 convolutions + BatchNorm + max-pooling + dropout (64, 128, 256, 512 filters) -> global average pooling -> Dense 512 -> softmax over 7 classes. Loss: categorical cross-entropy with label smoothing 0.1; optimizer: Adam (1e-3).

# 2\. Run the cell that contains the comment `# 1. Find validation data (or create it)`. It computes class weights and trains for up to 100 epochs with `ReduceLROnPlateau`, `EarlyStopping` and `ModelCheckpoint`. The best weights are saved to `emotion\_model.h5`.

# 3\. Run `# 9. Evaluate and plot training curves` and `# 10. Save the final model`.

# 

# Result: \*\*62.50 %\*\* accuracy.

# 

# \### Model 2 - MobileNetV2 transfer learning (2.59 M parameters, 61.19 %)

# 

# 1\. Run the cell that starts with `import os, shutil`. It first \*\*copies the Model 1 file to `emotion\_model\_cnn\_backup.h5`\*\* (so it is not overwritten), then builds MobileNetV2 (ImageNet weights, input resized from 48 x 48 to 96 x 96 and the grayscale channel copied to 3 channels).

# 2\. Run the cell that starts with `from tensorflow.keras.callbacks import ReduceLROnPlateau`. It trains in two phases: \*\*phase 1\*\* trains only the new classification head (backbone frozen); \*\*phase 2\*\* fine-tunes the backbone with a lower learning rate. The best weights are saved to `emotion\_model.h5`.

# 

# Result: \*\*61.19 %\*\* accuracy.

# 

# After running both: `emotion\_model\_cnn\_backup.h5` = Model 1, `emotion\_model.h5` = Model 2.

# 

# \---

# 

# \## 5. Run the improved model (Model 3)

# 

# Open `train\_emotion\_model\_v2.ipynb` in Colab with a \*\*GPU runtime\*\* and run the cells from top to bottom.

# 

# \### What was changed and why

# 

# | Problem found in Models 1 and 2 | Fix in Model 3 |

# |---|---|

# | The test set was also the validation set, so the score was optimistic | Separate train / validation / test split; test used once; duplicate check between splits |

# | `RandomRotation(0.08)` rotates up to +-29 degrees (Keras uses a fraction of a full turn) | `RandomRotation(0.03)` (about +-11 degrees) plus cutout (random erasing) |

# | Class weight of about 10.6 for "disgust" made early training unstable | Softened class weights (square root of the balanced weights) |

# | Many regularisers at once, and the learning rate dropped to 6e-5 by epoch 50 | SGD + Nesterov momentum, learning-rate warm-up and cosine decay, one moderate L2 |

# | Plain VGG-style stack, which was under-fitting (train about 66 %, validation about 62 %) | ResNet-18-style network with residual connections (about 11.2 M parameters) |

# | MobileNetV2 is built for large colour photos; 48 px faces give a final 3 x 3 feature map | Replaced by a network trained from scratch for 48 x 48 faces |

# | One prediction per image | Test-time augmentation (original + mirrored face) and an optional ensemble |

# 

# \### Cells

# 

# | Cell | What it does |

# |---|---|

# | `# 1. Imports, config, GPU` | all settings in one place (`WIDTHS`, `EPOCHS`, `BATCH`, `PEAK\_LR`, `CSV\_PATH`, ...). Turns on mixed precision when a GPU is present |

# | `# 2. Load data` | loads `train.npz`, `val.npz`, `test.npz` separately and checks for duplicates between splits |

# | `# 3. Data pipeline` | augmentation (training only), cutout, class weights |

# | `# 4. Model` | builds the ResNet and prints the parameter count |

# | `# 5. Training utilities` | learning-rate schedule, `train\_model()` function |

# | `# 6. Train the main model` | trains 60 epochs; roughly 30 - 45 minutes on a Colab T4 GPU (estimate) |

# | `# 7. Evaluate ONCE on the untouched test set` | accuracy with and without flip averaging, per-class report, confusion matrix, training curves |

# | `# 8. OPTIONAL ... ensemble` | trains two more models and averages all three (usually +1 - 2 points, 30 - 45 min each) |

# | `# 9. Files to use for real-time recognition` | lists the saved model files; download them (see the commented `files.download` lines) |

# 

# \### Settings you may want to change (cell 1)

# 

# \* `WIDTHS = (64, 128, 256, 512)` gives about 11.2 M parameters. `(48, 96, 192, 384)` gives about 6.3 M and `(32, 64, 128, 256)` about 2.8 M (faster, a little less accurate).

# \* `EPOCHS = 60`: more epochs rarely help; fewer (30 - 40) is fine for a quick trial.

# \* `CLASS\_WEIGHT\_MODE = 'sqrt'`: use `'none'` for the best overall accuracy, `'balanced'` for the best recall on rare classes (disgust).

# \* `USE\_ORIGINAL\_SPLITS = False` creates your own stratified 70 / 15 / 15 split instead.

# 

# After training, write the test accuracy into the table at the top of this README.

# 

# \---

# 

# \## 6. Real-time emotion detection with the camera

# 

# How it works:

# 

# 1\. The webcam provides a frame.

# 2\. OpenCV's Haar cascade detects faces and draws a box around each one.

# 3\. Each face is cropped, converted to grayscale, resized to 48 x 48 and divided by 255 (exactly like the training data).

# 4\. The trained model outputs 7 probabilities (the mirrored face is also classified and the results are averaged).

# 5\. Predictions are smoothed over frames so the label does not flicker, and the emotion with its confidence is written above the face.

# 

# > Face \*\*detection\*\* (where is the face?) is done by OpenCV. Emotion \*\*recognition\*\* (what expression?) is done by the trained network. The system does not identify who the person is.

# 

# \### Option A - on your laptop (recommended)

# 

# 1\. Download the trained model file(s) from Colab (for example `emotion\_resnet\_seed42.keras`) into the project folder.

# 2\. Install the requirements (section 2, Option B).

# 3\. Run:

# 

# ```

# python realtime\_emotion.py --models emotion\_resnet\_seed42.keras

# ```

# 

# A window opens with your camera image. Press \*\*q\*\* or \*\*Esc\*\* to quit.

# 

# More examples:

# 

# ```

# \# ensemble of three models (more accurate, slower)

# python realtime\_emotion.py --models emotion\_resnet\_seed42.keras emotion\_resnet\_seed1.keras emotion\_resnet\_seed2.keras

# 

# \# use the old models

# python realtime\_emotion.py --models emotion\_model\_cnn\_backup.h5 --no-flip

# python realtime\_emotion.py --models emotion\_model.h5 --no-flip

# 

# \# second camera / external webcam

# python realtime\_emotion.py --models emotion\_resnet\_seed42.keras --camera 1

# 

# \# run on a recorded video and save the annotated result

# python realtime\_emotion.py --models emotion\_resnet\_seed42.keras --source myclip.mp4 --save result.avi --no-display

# ```

# 

# Useful options: `--no-flip` (faster), `--alpha 0.4` (smoothing: 1 = none, lower = smoother), `--min-face 60` (smallest face in pixels).

# 

# \### Option B - inside Colab (browser camera)

# 

# At the end of `train\_emotion\_model\_v2.ipynb`, run the two cells in section 10. The first loads the model files (it uses the models you just trained, or list your own files in `MODEL\_PATHS`), the second opens the browser camera, allow camera access when the browser asks. Stop the cell to end the stream.

# 

# \---

# 

# \## 7. Comparison with published research

# 

# All numbers are test accuracies on FER2013 as reported by the authors. Protocols differ (single model vs. ensemble, extra training data), so treat them as reference points, not exact rankings.

# 

# | Work | Method | FER2013 accuracy | Link |

# |---|---|---|---|

# | Goodfellow et al. (2013), \*Challenges in Representation Learning: A report on three machine learning contests\* | Introduced FER2013 (ICML 2013 challenge). Human accuracy about 65 +- 5 %. The winner (Y. Tang) used a CNN with an SVM-style loss | 71.2 % (contest winner) | https://arxiv.org/abs/1307.0414 |

# | Singh \& Nasoz (2020), \*Facial Expression Recognition with Convolutional Neural Networks\* | Basic CNN with max-pooling and dropout | 61.7 % | https://digitalscholarship.unlv.edu/compsci\_fac\_articles/175 |

# | Lonkar (2021), \*Facial Expressions Recognition with Convolutional Neural Networks\* | Single CNN, tuned | 70.10 % | https://arxiv.org/abs/2107.08640 |

# | Pramerdorfer \& Kampel (2016), \*Facial Expression Recognition using Convolutional Neural Networks: State of the Art\* | Ensemble of VGG, ResNet and Inception style CNNs | 75.2 % (ensemble) | https://arxiv.org/abs/1612.02903 |

# | Khaireddin \& Chen (2021), \*Facial Emotion Recognition: State of the Art Performance on FER2013\* | Tuned VGG, single network, no extra data | 73.28 % | https://arxiv.org/abs/2105.03588 (code: https://github.com/usef-kh/fer) |

# | Pham, Vu \& Tran (ICPR 2020), \*Facial Expression Recognition using Residual Masking Network\* | ResNet with U-Net-style attention "masking" blocks | 74.14 % (76.82 % with ensemble) | https://arxiv.org/abs/2603.05937 (code: https://github.com/phamquiluan/ResidualMaskingNetwork) |

# | Fard \& Mahoor (2022), \*Ad-Corre: Adaptive Correlation-Based Loss for Facial Expression Recognition in the Wild\* | New loss function on Xception / ResNet50 | 72.03 % | https://astro.paperswithcode.com/paper/ad-corre-adaptive-correlation-based-loss-for |

# | Vignesh et al. (2023), \*A novel facial emotion recognition model using segmentation VGG-19 architecture\* | VGG-19 with U-Net segmentation blocks | 75.97 % | https://astro.paperswithcode.com/paper/a-novel-facial-emotion-recognition-model |

# | Roy et al. (2024), \*ResEmoteNet: Bridging Accuracy and Loss Reduction in Facial Emotion Recognition\* | Convolution + Squeeze-and-Excitation + residual blocks | 79.79 % (self-reported) | https://arxiv.org/abs/2409.10545 (code: https://github.com/ArnabKumarRoy02/ResEmoteNet) |

# | \*\*This project - Model 1\*\* | VGG-style CNN | 62.50 % | this repository |

# | \*\*This project - Model 2\*\* | MobileNetV2 transfer learning | 61.19 % | this repository |

# | \*\*This project - Model 3\*\* | ResNet-18 style + flip TTA (+ ensemble) | \*fill in\* | this repository |

# 

# More results: https://hyper.ai/en/sota/tasks/facial-expression-recognition/benchmark/facial-expression-recognition-on-fer2013

# 

# Notes on comparability:

# 

# \* The `fer2013\_clean.zip` used here has fewer images than the original 35,887 because duplicates are removed, so numbers are not strictly like-for-like.

# \* FER2013 labels are noisy (human accuracy is only about 65 %), so gains above 70 % are hard.

# 

# \---

# 

# \## 8. Troubleshooting

# 

# | Problem | Fix |

# |---|---|

# | `FileNotFoundError: /content/fer2013\_clean.zip` | Upload the zip to Colab first, or change `CSV\_PATH`. Uploaded files disappear when the Colab runtime resets |

# | `KeyError` / missing file inside the zip | The zip must contain `train.npz`, `val.npz`, `test.npz` (and `manifest\_clean.csv` for the original notebook). Recreate it with `prepare\_dataset.py` |

# | Training is extremely slow | No GPU. Runtime -> Change runtime type -> T4 GPU. The v2 notebook prints `GPUs: \[...]` at the start |

# | Out-of-memory on the GPU | Lower `BATCH` (128 -> 64) or use smaller `WIDTHS` |

# | `could not open the camera` | Close other apps using the camera, try `--camera 1`, and allow camera access for your terminal / Python in the operating-system privacy settings |

# | `Haar cascade file not found` | `pip install --force-reinstall opencv-python` |

# | `ModuleNotFoundError: keras` or TensorFlow errors | `pip install -r requirements.txt` in a fresh virtual environment (TensorFlow 2.16 or newer) |

# | Model file will not load | Use the same major TensorFlow / Keras version as the one used for training (Keras 3) |

# | Webcam is slow (low FPS) | Use one model, add `--no-flip`, or use smaller `WIDTHS` when training |

# | Labels jump between emotions | Lower `--alpha` (for example 0.25) for stronger smoothing; use good, front-facing light |

# 

# \---

# 

# \## 9. Limitations

# 

# \* The model recognises \*\*facial expressions\*\*, not what a person actually feels. Posed, exaggerated or culture-specific expressions can be misread.

# \* FER2013 images are low resolution (48 x 48), mostly frontal, and labels are noisy; accuracy drops with strong head rotation, glare, masks, glasses or very dark rooms.

# \* "Disgust" has far fewer training images than the other classes and is the hardest class.

# \* Do not use the predictions for decisions that affect people (hiring, grading, security) without proper validation and consent.

# 

# 

# 

# \## Credits

# 

# \* Dataset: FER2013, created by Pierre-Luc Carrier and Aaron Courville for the ICML 2013 Challenges in Representation Learning (distributed on Kaggle).

# \* Face detection: OpenCV Haar cascade.

# \* Built with TensorFlow / Keras, NumPy, scikit-learn, OpenCV.

