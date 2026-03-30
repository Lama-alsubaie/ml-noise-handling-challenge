# Machine Learning Challenge – Noise Handling

This project contains two tasks that apply machine learning techniques to handle noise in datasets:
1) Multi-label classification  
2) Noise removal (denoising)

---

## Files
- `Task 1.ipynb` – Multi-label classification
- `Task 2.ipynb` – Noise removal using ML

---

## Task 1: Multi-Label Classification

### Objective
Convert the original labels `y` into a **multi-label** target with two binary labels:
- **Odd or Not**: `1` if the digit is odd, `0` otherwise  
- **Greater Than 5**: `1` if the digit > 5, `0` otherwise

### Approach
- Dataset: `mnist_784` (OpenML)
- Target creation:
  - `Odd_or_Not = (y % 2 == 1)`
  - `Greater_Than_5 = (y > 5)`
  - Combined as `Y` with shape `(n_samples, 2)`
- Model:
  - `StandardScaler` + `MultiOutputClassifier(LogisticRegression)`
- Evaluation:
  - Subset Accuracy
  - Hamming Loss
  - F1 (Micro / Macro)
  - Precision (Micro / Macro)
  - Recall (Micro / Macro)
- Cross-validation:
  - 5-fold CV using `F1-micro`

### Output
The model achieved strong performance with stable cross-validation results, indicating good generalization.

---

## Task 2: Noise Removal Using Machine Learning

### Objective
Introduce noise into the input images and train a model to reconstruct the clean images.

### Approach
- Dataset: `mnist_784` (OpenML)
- Preprocessing:
  - Pixel normalization to `[0, 1]` using `MinMaxScaler`
- Noise generation:
  - Added Gaussian noise (mean=0, std=0.30)
  - Values clipped back to `[0, 1]`
- Split:
  - Train/test split (80/20)
- Model:
  - `KNeighborsRegressor` trained to map:
    - **Input:** noisy images
    - **Target:** clean images
- Evaluation:
  - Mean Squared Error (MSE) comparison:
    - `MSE (Noisy vs Clean)`
    - `MSE (Denoised vs Clean)`
  - Visualization:
    - Clean vs Noisy vs Denoised images

### Output
The denoising model reduced the error (lower MSE) and visually improved image quality compared to the noisy input.

---

## How to Run
1. Open `Task 1.ipynb` and run all cells.
2. Open `Task 2.ipynb` and run all cells.
3. Ensure the required libraries are installed:
   - numpy, matplotlib, scikit-learn

---

## Notes
- Task 1 uses multi-label learning with two binary targets.
- Task 2 uses a traditional ML model (KNN regression) for image denoising.