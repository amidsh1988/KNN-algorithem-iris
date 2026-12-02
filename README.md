# K-Nearest Neighbors (KNN) — Iris Dataset

A small machine-learning project demonstrating **K-Nearest Neighbors classification** with the built-in Iris dataset from scikit-learn.

## Dataset

The Iris dataset contains 150 samples, four numeric features, and three classes:

- Setosa
- Versicolor
- Virginica

## Project workflow

1. Load and inspect the Iris dataset.
2. Create a pandas DataFrame and perform basic exploratory data analysis.
3. Visualize pairwise feature relationships with a scatter matrix.
4. Plot petal length against petal width for a two-dimensional view.
5. Fit an initial KNN model using all four features, with six neighbors and Minkowski distance (`p=2`).
6. Predict the class of a sample.
7. Split the data into training and testing subsets (70/30), using `random_state=42` and stratification.
8. Fit a KNN model with five neighbors and report test accuracy.
9. Compare training and testing accuracy for neighbor counts from 1 to 29.

## Important implementation notes

- The two-feature scatter plot is only a visualization. Both KNN models use all four Iris features.
- The original model settings, train/test split, and KNN approach are retained.
- This project intentionally does not introduce feature scaling, cross-validation, or a different model-selection procedure.
- The neighbor-comparison loop repeatedly evaluates the same test set for different values of K. This is retained from the original experiment; in a more rigorous model-selection workflow, a validation set or cross-validation would be preferable.

## Requirements

- Python 3
- NumPy
- pandas
- Matplotlib
- scikit-learn
- Jupyter Notebook (to run the notebook)

## Installation

```bash
python -m pip install -r requirements.txt
```

## Run the project

Run the script:

```bash
python "KNN algorithem.py"
```

Or open `KNN algorithem.ipynb` in Jupyter Notebook and run the cells in order.

## Author

Amid Seyedhashemi — [@amidsh1988](https://github.com/amidsh1988)
