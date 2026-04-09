# Embryo Developmental Stage Classification

This project aims to automate the classification of human embryo morphokinetic developmental stages from time-lapse imaging. The staging process in embryo development follows a strict, sequential order. Therefore, the problem is formulated not just as a standard classification task, but as an **ordinal classification task**, taking advantage of a custom loss function that specifically encodes this strict developmental sequence.

## Dataset

- **Name:** Human Embryo Time-Lapse Dataset 
- **Source:** Zenodo 6390798 (Used via Kaggle `abhishekbuddiga06/embryo-dataset`)
- **Details:** The dataset tracks embryos through 16 chronological morphokinetic stages:
`tPB2 → tPNa → tPNf → t2 → t3 → t4 → t5 → t6 → t7 → t8 → t9+ → tM → tSB → tB → tEB → tHB`

*Note: Due to a very low number of samples in the final stage (`tHB`), it is merged into the preceding stage (`tEB`) during preprocessing to stabilize training.*

## Approach and Models

This project utilizes deep transfer learning with a focus on custom loss function optimization to handle the inherently ordinal nature of the targets.

### Backbone Models Compared
Pre-trained CNN architectures from `torchvision` (initialized with ImageNet weights) have their classification heads adjusted to the 15 output classes:
1. MobileNetV2
2. InceptionV3
3. VGG16
4. VGG19

### Loss Functions Evaluated
A standard cross-entropy loss assigns an equal penalty to every wrong prediction, regardless of how far the prediction is from the target. For embryos, confusing adjacent stages (e.g., predicting `t4` when true is `t5`) is a much smaller clinical error than jumping across several stages (e.g., predicting `tPB2` for `tHB`). 

We evaluate two distinct approaches:

### 1. Phase A (Baseline): Weighted Cross-Entropy (WCE)
Standard cross-entropy penalizes any misclassification equally. We use inverse-frequency class weighting to account for the highly imbalanced nature of temporal stage durations.

`L_WCE = - w_y * log(p_y)`
*(where `w_y` is the class weight, and `p_y` is the predicted probability for the true class)*

### 2. Phase B: Weighted Ordinal Cross-Entropy (WOCE)
A custom loss function designed to explicitly penalize ordinal classification errors.

`L_WOCE = L_WCE + (gamma * L_NOP)`

It combines the baseline WCE with a **Normalised Ordinal Penalty (NOP)**:

`L_NOP = [1 / (K - 1)] * SUM( p_k * |k - y| )`
- `K`: Total number of classes
- `p_k`: Predicted probability for class `k`
- `|k - y|`: Absolute distance between predicted class `k` and true class `y`

**Why WOCE works better for embryos:**
- If the model is confident and correct, `L_NOP ≈ 0`.
- If the model misses by a large margin (e.g., predicting `tHB` when it's actually `tPB2`), the `|k - y|` multiplier becomes large, introducing a significantly harsher penalty than standard CE.
- This creates a loss function that inherently understands the chronology of embryo development, resulting in a model that if incorrect, predicts a stage very close to the true developmental phase.

## Requirements

This notebook uses standard deep learning and data manipulation libraries:
- Python 3
- PyTorch & Torchvision
- NumPy, Pandas
- Scikit-learn
- PIL (Pillow)
- tqdm

A GPU (e.g., NVIDIA Tesla T4) is highly recommended for reasonable training speeds.

## How to Run

1. **Environment Setup:** Ensure you have Jupyter Notebook or JupyterLab installed along with the dependencies listed above. If running on Kaggle or Google Colab, you can upload the `.ipynb` file directly.
2. **Dataset Configuration:** The dataset paths (`IMG_ROOT` and `ANN_ROOT`) are hardcoded for Kaggle paths (`/kaggle/input/...`). You will need to download the dataset and update these variables in **Cell 2**.
3. **Execution:** Run the notebook cells sequentially. 
    - The code processes annotations.
    - Performs an embryo-level train/validation/test split (to prevent data leakage where frames from the same embryo bleed across splits).
    - Trains all backbone configurations on both baseline and custom loss functions.
    - Saves the evaluated model checkpoints and metadata dictionaries into the `saved_models/` directory.

## Results

After execution, the notebook automatically compares the baseline model performance against the WOCE loss models, calculates the `Accuracy` and `Weighted F1 Score`, and drops a detailed summary comparison as `results_comparison.csv`. Detailed classification reports are available iteratively within the notebook outputs.
