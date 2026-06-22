# ============================================
# IRIS FLOWER CLASSIFICATION PROJECT
# ============================================

# Import libraries
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Import dataset and ML tools
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# ============================================
# STEP 1: LOAD DATASET
# ============================================

# Load iris dataset
iris = load_iris()

# Convert dataset into DataFrame
data = pd.DataFrame(
    data=iris.data,
    columns=iris.feature_names
)

# Add target column
data['species'] = iris.target

# Replace numbers with flower names
data['species'] = data['species'].map({
    0: 'setosa',
    1: 'versicolor',
    2: 'virginica'
})

# Show first 5 rows
print("\nFirst 5 Rows of Dataset:\n")
print(data.head())


# ============================================
# STEP 2: DATA VISUALIZATION
# ============================================

print("\nDataset Information:\n")
print(data.info())

print("\nDataset Description:\n")
print(data.describe())

# Pairplot visualization
sns.pairplot(data, hue='species')
plt.show()


# ============================================
# STEP 3: PREPARE INPUT AND OUTPUT
# ============================================

# Features (input data)
X = iris.data

# Labels (output data)
y = iris.target


# ============================================
# STEP 4: SPLIT TRAINING AND TESTING DATA
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Size:", len(X_train))
print("Testing Data Size:", len(X_test))


# ============================================
# STEP 5: TRAIN MACHINE LEARNING MODEL
# ============================================

# Create model
model = KNeighborsClassifier(n_neighbors=3)

# Train model
model.fit(X_train, y_train)

print("\nModel Training Completed!")


# ============================================
# STEP 6: MAKE PREDICTIONS
# ============================================

# Predict test data
y_pred = model.predict(X_test)

print("\nPredictions:\n")
print(y_pred)


# ============================================
# STEP 7: EVALUATE MODEL
# ============================================

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:")
print(accuracy * 100, "%")

# Classification report
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Confusion matrix
print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))


# ============================================
# STEP 8: TEST WITH NEW FLOWER DATA
# ============================================

# Example flower measurements
# [sepal length, sepal width, petal length, petal width]

new_flower = [[5.1, 3.5, 1.4, 0.2]]

prediction = model.predict(new_flower)

# Convert prediction number to flower name
flower_name = iris.target_names[prediction][0]

print("\nPredicted Flower Type:")
print(flower_name)