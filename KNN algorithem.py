"""K-Nearest Neighbors classification on the Iris dataset.

This script preserves the original workflow and model settings:
- Initial model: 6 neighbors, Minkowski distance with p=2.
- Evaluation model: 5 neighbors with a stratified 70/30 train-test split.
- Neighbor comparison: K values from 1 through 29.

The two-feature scatter plot is for visualization only. Model fitting uses
all four Iris features.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier


# Load the Iris dataset
iris = datasets.load_iris()

print("Dataset shape:", iris.data.shape)
print("Feature names:", iris.feature_names)
print("Target names:", iris.target_names)

# Create a DataFrame for exploratory data analysis
iris_df = pd.DataFrame(iris.data, columns=iris.feature_names)
iris_df["target"] = iris.target
print("\nFirst five rows of the dataset:")
print(iris_df.head())

# Visual exploratory data analysis
pd.plotting.scatter_matrix(
    iris_df,
    c=iris.target,
    figsize=[11, 11],
    s=150,
)
plt.show()

# Visualize petal length and petal width (two features only)
x = iris.data[:, [2, 3]]
y = iris.target

plt.scatter(x[:, 0], x[:, 1], c=y)
plt.xlabel("Petal length (cm)")
plt.ylabel("Petal width (cm)")
plt.title("Iris classes by petal measurements")
plt.show()

# Fit the initial KNN model using all four features
x = iris.data
y = iris.target

knn = KNeighborsClassifier(
    n_neighbors=6,
    metric="minkowski",
    p=2,
)
knn.fit(x, y)

# Predict the class of a sample
sample = np.array([[5, 3, 1, 0.2]])
predicted_class = knn.predict(sample)
print("\nPredicted class index:", predicted_class[0])
print("Predicted class name:", iris.target_names[predicted_class[0]])

# Split the data into training and testing subsets
x_train, x_test, y_train, y_test = train_test_split(
    iris.data,
    iris.target,
    test_size=0.3,
    random_state=42,
    stratify=iris.target,
)

# Train and evaluate a KNN model with five neighbors
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(x_train, y_train)

y_predict = knn.predict(x_test)
print("\nPredicted labels for the test set:")
print(y_predict)

test_accuracy_score = knn.score(x_test, y_test)
print("Test accuracy:", test_accuracy_score)

# Compare training and testing accuracy for K values from 1 to 29
neighbors = np.arange(1, 30)
train_accuracy = np.empty(len(neighbors))
test_accuracy = np.empty(len(neighbors))

for i, k in enumerate(neighbors):
    knn_model = KNeighborsClassifier(n_neighbors=k)
    knn_model.fit(x_train, y_train)
    train_accuracy[i] = knn_model.score(x_train, y_train)
    test_accuracy[i] = knn_model.score(x_test, y_test)

plt.plot(neighbors, test_accuracy, label="Testing Accuracy")
plt.plot(neighbors, train_accuracy, label="Training Accuracy")
plt.legend()
plt.xlabel("Number of Neighbors (K)")
plt.ylabel("Accuracy")
plt.title("KNN: Training vs. Testing Accuracy")
plt.xticks(neighbors)
plt.grid(True)
plt.show()
