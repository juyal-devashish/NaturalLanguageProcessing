
# HW1

Implementation of Logistic Regression classifiers for detecting machine-generated vs. human-generated text, as part of the NLP Class.

The files are structured as such:
* Part 1: Preprocessing & tokenization (`tokenizers.py`)
* Part 2: Logistic Regression from scratch in NumPy with SGD
* Part 3: Logistic Regression in PyTorch, with experiments on learning rate, L2 regularization, and tokenization strategies

---

## Setup

I provide a list of package requirements in `requirements.txt`. You can create a conda environment and install all dependencies with:

```bash
conda create --name hw1 --file requirements.txt
conda activate hw1
```

Alternatively, install with pip:

```bash
pip install -r requirements.txt
```

This project was developed with **Python 3.6** and tested with the versions pinned in `requirements.txt`. Key dependencies include:

* `numpy==1.19.5`
* `pandas==1.1.5`
* `scikit-learn==0.24.2` (for evaluation only)
* `scipy==1.5.4`
* `matplotlib==3.3.4`, `seaborn==0.11.2`
* `torch==1.10.2`

---

## Data

The homework uses three CSV files provided in class. Make sure they are in the same folder as the notebooks for a successful execution:

* **`train.csv`** – 50K labeled generations for training
* **`dev.csv`** – labeled validation data for evaluation and tuning
* **`test.csv`** – unlabeled test set for Kaggle submission

---

## Repository Structure

* `tokenizers.py` – Preprocessing and feature extraction

  * Implements two tokenization pipelines:
    * `tokenize` (basic whitespace split, no cleaning)
    * `better_tokenize` (lowercasing, regex cleaning, filtering out short tokens)
  * Provides utilities for building term-document matrices (`build_term_doc_matrix_basic`, `build_term_doc_matrix`)
  * Includes matching validation set functions (`build_val_matrix_basic`, `build_val_matrix`)

* `HW1 Part 2.ipynb` – Logistic Regression from scratch in NumPy
  * Uses term-document matrices from `tokenizers.py`
  * Implements logistic regression with **SGD**
  * Tracks training **loss and F1-score** every 50 steps
  * Saves predictions on `test.csv` for Kaggle submission

* `HW1 Part 3 (1).ipynb` – Logistic Regression in PyTorch
  * Reimplements classifier with PyTorch tensors and autograd
  * Experiments with learning rate, L2 regularization, and tokenization strategies
  * Analyzes top features and compares regularized vs. unregularized models
  * Generates Kaggle predictions

---

## Running the Code

### 1. Preprocessing (Part 1)

Import and use the tokenization utilities:

```python
from tokenizers import build_term_doc_matrix, build_val_matrix

X_train, word_indices = build_term_doc_matrix(df_train, min_freq=250)
X_val = build_val_matrix(df_val, word_indices)
```

Switch between basic and better tokenization by replacing `build_term_doc_matrix` with `build_term_doc_matrix_basic`.

### 2. Training with NumPy (Part 2)

Open `HW1 Part 2.ipynb` and run all cells sequentially to:

* Train logistic regression with SGD from scratch
* Evaluate on `dev.csv`
* Plot training curves
* Generate `submission.csv` for Kaggle

### 3. Training with PyTorch (Part 3)

Open `HW1 Part 3 (1).ipynb` and run all cells sequentially to:

* Train logistic regression in PyTorch
* Adjust hyperparameters (learning rate, L2 regularization, epochs)
* Compare tokenization methods from `tokenizers.py`
* Output a Kaggle submission file

---

## Reproducing Experiments

The notebooks reproduce the following experiments required for the homework. On running cells sequentially same results can be reproduced thanks to random seeding.

---

## Notes

* All logistic regression implementations are from scratch (no `sklearn.LogisticRegression`).
* Kaggle is used for validating predictions, not as a leaderboard competition.
* Debugging tip: watch the loss curves; divergence often means a bug in the gradient step or too high a learning rate.

