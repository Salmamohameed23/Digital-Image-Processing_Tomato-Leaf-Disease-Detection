# Tomato Leaf Disease Detection (Feature-Based ML)

Classical machine-learning pipeline for detecting tomato leaf conditions:
- `healthy`
- `early_blight`
- `late_blight`

The notebook builds a full workflow:
1) Load dataset (folders per class)  
2) Preprocess + segment the leaf region  
3) Extract hand-crafted features  
4) Train & evaluate models (KNN, SVM, and tuned SVM via GridSearchCV)  
5) Show confusion matrices + sample predictions

## Project structure
- `notebooks/` — main notebook
- `data/` — put your dataset folders here:
  - `data/healthy/`
  - `data/early_blight/`
  - `data/late_blight/`
- `results/` — saved figures (confusion matrices, examples, etc.)

## How to run
```bash
pip install -r requirements.txt
jupyter notebook
```
Open: `notebooks/tomato_leaf_disease_detection.ipynb`

## Tip for a strong GitHub portfolio
Export and commit:
- confusion matrix images
- a small `results/` report figure (accuracy comparison)
- a short write-up in the README (what features worked best and why)
