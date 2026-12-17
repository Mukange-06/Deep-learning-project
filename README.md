============================================================================
FACIAL EMOTION RECOGNITION WITH DEEP LEARNING AND COMPUTER VISION
============================================================================

Classifies a face image into 7 emotions (angry, disgust, fear, happy,
neutral, sad, surprise) with convolutional neural networks trained on the
FER2013 dataset, and runs the trained model in real time on a webcam. OpenCV
finds the face and the neural network predicts the emotion.


THE THREE MODELS
----------------

MODEL 1 - VGG-style CNN built from scratch
  Notebook:      train_emotion_model1.ipynb
  Parameters:    4,960,199 (4.96 M)
  Test accuracy: 62.50 %

MODEL 2 - MobileNetV2 transfer learning (ImageNet, 2-phase fine-tuning)
  Notebook:      train_emotion_model1.ipynb
  Parameters:    2,588,743 (2.59 M)
  Test accuracy: 61.19 %

MODEL 3 (IMPROVED) - ResNet-18-style network, flip test-time augmentation,
optional ensemble
  Notebook:      train_emotion_model_v2.ipynb
  Parameters:    11,180,871 (11.2 M)
  Test accuracy: fill in after training: ____ %

Note: Models 1 and 2 used the test set to choose the best checkpoint, so
their numbers are slightly optimistic. Model 3 uses a separate train /
validation / test split and touches the test set only once, at the end.


CONTENTS
--------

  1. Project files
  2. Setup
  3. Dataset (Kaggle) and how to load it
  4. Run Model 1 and Model 2 (original notebook)
  5. Run the improved model (Model 3)
  6. Real-time emotion detection with the camera
  7. Comparison with published research
  8. Troubleshooting
  9. Limitations


============================================================================
1. PROJECT FILES
============================================================================

  README.txt                      this file
  requirements.txt               Python packages for running the scripts locally
  prepare_dataset.py             builds fer2013_clean.zip from Kaggle data
  train_emotion_model1.ipynb     Model 1 (CNN) and Model 2 (MobileNetV2)
  train_emotion_model_v2.ipynb   improved model + ensemble + webcam cells
  realtime_emotion.py            real-time webcam emotion detection

Files created by training (not stored in Git, they can be large):

  emotion_model_cnn_backup.h5    Model 1 (saved when Model 2 starts)
  emotion_model.h5               Model 2 (MobileNetV2)
  emotion_resnet_seed42.keras    Model 3, main model (ready for the webcam)
  emotion_resnet_seed1.keras     optional extra ensemble member
  emotion_resnet_seed2.keras     optional extra ensemble member


============================================================================
2. SETUP
============================================================================

Option A - Google Colab (recommended for training, free GPU)

  1. Open the notebook in Colab (upload it, or open it from GitHub).
  2. Runtime -> Change runtime type -> T4 GPU.
  3. Upload fer2013_clean.zip (see section 3) to /content/ using the file
     panel on the left.

Option B - your own computer

Python 3.10 - 3.12 is recommended.

Windows:

    py -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

macOS / Linux:

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

Training on a laptop CPU is very slow. Train in Colab, then download the
model files and run the webcam script locally (section 6).


============================================================================
3. DATASET (KAGGLE) AND HOW TO LOAD IT
============================================================================


3.1 Download FER2013 from Kaggle
--------------------------------

FER2013 contains 35,887 grayscale face images of 48 x 48 pixels in 7
classes.

Image-folder version (used in this project):

    https://www.kaggle.com/datasets/msambare/fer2013

Original competition page (CSV version, "Challenges in Representation
Learning: Facial Expression Recognition Challenge"):

    https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data

You need a free Kaggle account. Either click Download on the dataset page,
or use the Kaggle command line tool:

    pip install kaggle
    kaggle datasets download -d msambare/fer2013

The command line tool needs your API token in ~/.kaggle/kaggle.json (on
Windows: C:\Users\YOUR-NAME\.kaggle\kaggle.json). Create the token on Kaggle
under Settings -> API.

Unzip the download so that you have this layout:

  fer2013/
    train/   angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/   (jpg images)
    test/    angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/

Class numbers used everywhere in this project:

  0 = angry     1 = disgust   2 = fear      3 = happy
  4 = neutral   5 = sad       6 = surprise


3.2 Build fer2013_clean.zip
---------------------------

The notebooks load one file, fer2013_clean.zip, that contains train.npz,
val.npz, test.npz (arrays X = images, y = labels) and manifest_clean.csv.
Create it with the helper script:

    python prepare_dataset.py --src path/to/fer2013 --out fer2013_clean.zip

The script:

  - reads every image as 48 x 48 grayscale,
  - removes exact duplicate images, including images that appear in both
    train and test (they would inflate the test accuracy),
  - splits the train folder into train + validation (stratified, 12 %
    validation; change with --val-frac),
  - prints the number of images per class and split.

Add --dedupe-dhash to also remove near-identical images (stricter cleaning).
If you already have your own fer2013_clean.zip with the same four files
inside, you can use it directly.


3.3 Load the dataset in the notebook
------------------------------------

Upload fer2013_clean.zip to Colab (/content/fer2013_clean.zip). Both
notebooks read it from the variable CSV_PATH:

    CSV_PATH = "/content/fer2013_clean.zip"

Change this path if you store the zip somewhere else (for example in Google
Drive after drive.mount('/content/drive')). The loading cell reads the three
splits, scales the pixels to 0 - 1 and reshapes them to (N, 48, 48, 1).
Check that the printed shapes and class counts look right before training.


============================================================================
4. RUN MODEL 1 AND MODEL 2 (ORIGINAL NOTEBOOK)
============================================================================

Open train_emotion_model1.ipynb. Run the cells from top to bottom. Each cell
is identified by a comment or line it contains (use the notebook search if
needed).

Common cells (run first, once)

  Cell containing  # 1. Imports
      imports TensorFlow, pandas, etc.

  Cell containing  # 2. Load the CSV
      reads manifest_clean.csv from the zip (set CSV_PATH first)

  Cell containing  # 4. Load train, val, and test arrays
      loads and normalises all images (48 x 48 x 1, values 0 - 1)

  Cell containing  # 5. Preview a few samples
      shows sample faces to confirm the data is correct

  Cell containing  # 6. Train/test split
      random 80 / 20 split (27,177 train / 6,795 test)

Model 1 - VGG-style CNN (4.96 M parameters, 62.50 %)

  1. Run the cell that contains the line  L2 = regularizers.l2(1e-4).  It
     builds the network and prints the model summary. Architecture: data
     augmentation (flip, rotation, zoom, translation); 4 blocks of two 3x3
     convolutions + BatchNorm + max-pooling + dropout (64, 128, 256, 512
     filters); global average pooling; Dense 512; softmax over 7 classes.
     Loss: categorical cross-entropy with label smoothing 0.1. Optimizer:
     Adam (1e-3).
  2. Run the cell that contains the comment  # 1. Find validation data (or
     create it).  It computes class weights and trains for up to 100 epochs
     with ReduceLROnPlateau, EarlyStopping and ModelCheckpoint. The best
     weights are saved to emotion_model.h5.
  3. Run the cells  # 9. Evaluate and plot training curves  and  # 10. Save
     the final model.

Result: 62.50 % accuracy.

Model 2 - MobileNetV2 transfer learning (2.59 M parameters, 61.19 %)

  1. Run the cell that starts with  import os, shutil.  It first copies the
     Model 1 file to emotion_model_cnn_backup.h5 (so it is not overwritten),
     then builds MobileNetV2 (ImageNet weights, input resized from 48 x 48
     to 96 x 96 and the grayscale channel copied to 3 channels).
  2. Run the cell that starts with  from tensorflow.keras.callbacks import
     ReduceLROnPlateau.  It trains in two phases. Phase 1 trains only the
     new classification head (backbone frozen). Phase 2 fine-tunes the
     backbone with a lower learning rate. The best weights are saved to
     emotion_model.h5.

Result: 61.19 % accuracy.

After running both: emotion_model_cnn_backup.h5 = Model 1, and
emotion_model.h5 = Model 2.


============================================================================
5. RUN THE IMPROVED MODEL (MODEL 3)
============================================================================

Open train_emotion_model_v2.ipynb in Colab with a GPU runtime and run the
cells from top to bottom.


What was changed and why
------------------------

  Problem: the test set was also the validation set, so the score was
  optimistic.
      Fix: separate train / validation / test split; test used once;
      duplicate check between splits.

  Problem: RandomRotation(0.08) rotates up to +-29 degrees (Keras uses a
  fraction of a full turn).
      Fix: RandomRotation(0.03), about +-11 degrees, plus cutout (random
      erasing).

  Problem: a class weight of about 10.6 for "disgust" made early training
  unstable.
      Fix: softened class weights (square root of the balanced weights).

  Problem: many regularisers at once, and the learning rate dropped to 6e-5
  by epoch 50.
      Fix: SGD + Nesterov momentum, learning-rate warm-up and cosine decay,
      one moderate L2.

  Problem: a plain VGG-style stack that was under-fitting (train about 66 %,
  validation about 62 %).
      Fix: ResNet-18-style network with residual connections (about 11.2 M
      parameters).

  Problem: MobileNetV2 is built for large colour photos; 48 px faces give a
  final 3 x 3 feature map.
      Fix: replaced by a network trained from scratch for 48 x 48 faces.

  Problem: one prediction per image.
      Fix: test-time augmentation (original + mirrored face) and an optional
      ensemble.


Cells of the notebook
---------------------

  # 1. Imports, config, GPU
      all settings in one place (WIDTHS, EPOCHS, BATCH, PEAK_LR, CSV_PATH,
      ...). Turns on mixed precision when a GPU is present.

  # 2. Load data
      loads train.npz, val.npz, test.npz separately and checks for
      duplicates between splits.

  # 3. Data pipeline
      augmentation (training only), cutout, class weights.

  # 4. Model
      builds the ResNet and prints the parameter count.

  # 5. Training utilities
      learning-rate schedule and the train_model() function.

  # 6. Train the main model
      trains 60 epochs; roughly 30 - 45 minutes on a Colab T4 GPU
      (estimate).

  # 7. Evaluate ONCE on the untouched test set
      accuracy with and without flip averaging, per-class report, confusion
      matrix, training curves.

  # 8. OPTIONAL ... ensemble
      trains two more models and averages all three (usually +1 - 2 points,
      30 - 45 minutes each).

  # 9. Files to use for real-time recognition
      lists the saved model files; download them (see the commented
      files.download lines).


Settings you may want to change (first cell)
--------------------------------------------

  - WIDTHS = (64, 128, 256, 512) gives about 11.2 M parameters. (48, 96,
    192, 384) gives about 6.3 M and (32, 64, 128, 256) about 2.8 M (faster,
    a little less accurate).
  - EPOCHS = 60. More epochs rarely help; 30 - 40 is fine for a quick trial.
  - CLASS_WEIGHT_MODE = 'sqrt'. Use 'none' for the best overall accuracy, or
    'balanced' for the best recall on rare classes (disgust).
  - USE_ORIGINAL_SPLITS = False creates your own stratified 70 / 15 / 15
    split instead.

After training, write the test accuracy into the Model 3 entries at the top
of this file and in section 7.


============================================================================
6. REAL-TIME EMOTION DETECTION WITH THE CAMERA
============================================================================

How it works:

  1. The webcam provides a frame.
  2. OpenCV's Haar cascade detects faces and draws a box around each one.
  3. Each face is cropped, converted to grayscale, resized to 48 x 48 and
     divided by 255 (exactly like the training data).
  4. The trained model outputs 7 probabilities (the mirrored face is also
     classified and the results are averaged).
  5. Predictions are smoothed over frames so the label does not flicker, and
     the emotion with its confidence is written above the face.

Face detection (where is the face?) is done by OpenCV. Emotion recognition
(what expression?) is done by the trained network. The system does not
identify who the person is.


Option A - on your laptop (recommended)
---------------------------------------

  1. Download the trained model file(s) from Colab (for example
     emotion_resnet_seed42.keras) into the project folder.
  2. Install the requirements (section 2, Option B).
  3. Run:

    python realtime_emotion.py --models emotion_resnet_seed42.keras

A window opens with your camera image. Press q or Esc to quit.

More examples:

  REM ensemble of three models (more accurate, slower)
  python realtime_emotion.py --models emotion_resnet_seed42.keras emotion_resnet_seed1.keras emotion_resnet_seed2.keras

  REM use the old models
  python realtime_emotion.py --models emotion_model_cnn_backup.h5 --no-flip
  python realtime_emotion.py --models emotion_model.h5 --no-flip

  REM second camera / external webcam
  python realtime_emotion.py --models emotion_resnet_seed42.keras --camera 1

  REM run on a recorded video and save the annotated result
  python realtime_emotion.py --models emotion_resnet_seed42.keras --source myclip.mp4 --save result.avi --no-display

(Lines starting with REM are only explanations. Do not type them.)

Useful options: --no-flip (faster), --alpha 0.4 (smoothing: 1 = none, lower
= smoother), --min-face 60 (smallest face in pixels).


Option B - inside Colab (browser camera)
----------------------------------------

At the end of train_emotion_model_v2.ipynb, run the two cells in section 10.
The first loads the model files (it uses the models you just trained, or
list your own files in MODEL_PATHS). The second opens the browser camera;
allow camera access when the browser asks. Stop the cell to end the stream.


============================================================================
7. COMPARISON WITH PUBLISHED RESEARCH
============================================================================

All numbers are test accuracies on FER2013 as reported by the authors.
Protocols differ (single model versus ensemble, extra training data), so
treat them as reference points, not exact rankings.

 1. Goodfellow et al. (2013) - "Challenges in Representation Learning: A
     report on three machine learning contests"
    Method:   Introduced FER2013 (ICML 2013 challenge). Human accuracy about
              65 +- 5 %. The contest winner (Y. Tang) used a CNN with an
              SVM-style loss.
    Accuracy: 71.2 % (contest winner)
    Link:     https://arxiv.org/abs/1307.0414

 2. Singh and Nasoz (2020) - "Facial Expression Recognition with
     Convolutional Neural Networks"
    Method:   Basic CNN with max-pooling and dropout.
    Accuracy: 61.7 %
    Link:     https://digitalscholarship.unlv.edu/compsci_fac_articles/175

 3. Lonkar (2021) - "Facial Expressions Recognition with Convolutional
     Neural Networks"
    Method:   Single CNN, tuned.
    Accuracy: 70.10 %
    Link:     https://arxiv.org/abs/2107.08640

 4. Pramerdorfer and Kampel (2016) - "Facial Expression Recognition using
     Convolutional Neural Networks: State of the Art"
    Method:   Ensemble of VGG, ResNet and Inception style CNNs.
    Accuracy: 75.2 % (ensemble)
    Link:     https://arxiv.org/abs/1612.02903

 5. Khaireddin and Chen (2021) - "Facial Emotion Recognition: State of the
     Art Performance on FER2013"
    Method:   Tuned VGG, single network, no extra training data.
    Accuracy: 73.28 %
    Link:     https://arxiv.org/abs/2105.03588
              Code: https://github.com/usef-kh/fer

 6. Pham, Vu and Tran (ICPR 2020) - "Facial Expression Recognition using
     Residual Masking Network"
    Method:   ResNet with U-Net-style attention "masking" blocks.
    Accuracy: 74.14 % (76.82 % with ensemble)
    Link:     https://arxiv.org/abs/2603.05937
              Code: https://github.com/phamquiluan/ResidualMaskingNetwork

 7. Fard and Mahoor (2022) - "Ad-Corre: Adaptive Correlation-Based Loss for
     Facial Expression Recognition in the Wild"
    Method:   New loss function on Xception / ResNet50.
    Accuracy: 72.03 %
    Link:     https://astro.paperswithcode.com/paper/ad-corre-adaptive-correlation-based-loss-for

 8. Vignesh et al. (2023) - "A novel facial emotion recognition model using
     segmentation VGG-19 architecture"
    Method:   VGG-19 with U-Net segmentation blocks.
    Accuracy: 75.97 %
    Link:     https://astro.paperswithcode.com/paper/a-novel-facial-emotion-recognition-model

 9. Roy et al. (2024) - "ResEmoteNet: Bridging Accuracy and Loss Reduction
     in Facial Emotion Recognition"
    Method:   Convolution + Squeeze-and-Excitation + residual blocks.
    Accuracy: 79.79 % (self-reported)
    Link:     https://arxiv.org/abs/2409.10545
              Code: https://github.com/ArnabKumarRoy02/ResEmoteNet

This project:

  - Model 1 - VGG-style CNN: 62.50 %
  - Model 2 - MobileNetV2 transfer learning: 61.19 %
  - Model 3 - ResNet-18 style + flip TTA (+ ensemble): fill in after
    training

More results on the community leaderboard:

    https://hyper.ai/en/sota/tasks/facial-expression-recognition/benchmark/facial-expression-recognition-on-fer2013

Notes on comparability:

  - The fer2013_clean.zip used here has fewer images than the original
    35,887 because duplicates are removed, so the numbers are not strictly
    like-for-like.
  - FER2013 labels are noisy (human accuracy is only about 65 %), so gains
    above 70 % are hard.


============================================================================
8. TROUBLESHOOTING
============================================================================

  FileNotFoundError: /content/fer2013_clean.zip
      Upload the zip to Colab first, or change CSV_PATH. Uploaded files
      disappear when the Colab runtime resets.

  KeyError or a missing file inside the zip
      The zip must contain train.npz, val.npz, test.npz (and
      manifest_clean.csv for the original notebook). Recreate it with
      prepare_dataset.py.

  Training is extremely slow
      No GPU. Runtime -> Change runtime type -> T4 GPU. The v2 notebook
      prints the GPU list at the start.

  Out of memory on the GPU
      Lower BATCH (128 -> 64) or use smaller WIDTHS.

  "could not open the camera"
      Close other apps that use the camera, try --camera 1, and allow camera
      access for your terminal / Python in the operating-system privacy
      settings.

  "Haar cascade file not found"
      pip install --force-reinstall opencv-python

  ModuleNotFoundError: keras, or TensorFlow errors
      pip install -r requirements.txt in a fresh virtual environment
      (TensorFlow 2.16 or newer).

  A model file will not load
      Use the same major TensorFlow / Keras version as the one used for
      training (Keras 3).

  The webcam is slow (low FPS)
      Use one model, add --no-flip, or use smaller WIDTHS when training.

  Labels jump between emotions
      Lower --alpha (for example 0.25) for stronger smoothing, and use good,
      front-facing light.


============================================================================
9. LIMITATIONS
============================================================================

  - The model recognises facial expressions, not what a person actually
    feels. Posed, exaggerated or culture-specific expressions can be
    misread.
  - FER2013 images are low resolution (48 x 48), mostly frontal, and the
    labels are noisy. Accuracy drops with strong head rotation, glare,
    masks, glasses or very dark rooms.
  - "Disgust" has far fewer training images than the other classes and is
    the hardest class.
  - Do not use the predictions for decisions that affect people (hiring,
    grading, security) without proper validation and consent.


============================================================================
CREDITS
============================================================================

  - Dataset: FER2013, created by Pierre-Luc Carrier and Aaron Courville for
    the ICML 2013 Challenges in Representation Learning (distributed on
    Kaggle).
  - Face detection: OpenCV Haar cascade.
  - Built with TensorFlow / Keras, NumPy, scikit-learn and OpenCV.