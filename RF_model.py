## FILE: RF_model

#################################
# 1. Import Libraries
#################################
import numpy as np
import time
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from tensorflow.keras.datasets import fashion_mnist
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

#################################
# 2. Load Dataset
#################################
(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()

# Normalize to [0,1]
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# IMPORTANT: Flatten images (28x28 → 784)
x_train = x_train.reshape(60000, 28*28)
x_test = x_test.reshape(10000, 28*28)

#################################
# 3. Create Random Forest Model
#################################
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    n_jobs=-1,
    random_state=42
)

#################################
# 4. Train Model & Measure Time
#################################
start_time = time.time()
model.fit(x_train, y_train)
training_time = time.time() - start_time

print(f"\nRF Model Training time: {training_time:.2f} seconds")

#################################
# 5. Predictions
#################################
y_train_pred = model.predict(x_train)
y_test_pred = model.predict(x_test)

#################################
# 6. Accuracy
#################################
train_acc = accuracy_score(y_train, y_train_pred)
test_acc = accuracy_score(y_test, y_test_pred)

print(f"\nRF Train Accuracy: {train_acc:.4f}")
print(f"RF Test Accuracy: {test_acc:.4f}")

#################################
# 7. Confusion Matrices
#################################
class_names = [
    "T-shirt", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle Boot"
]

cm_train = confusion_matrix(y_train, y_train_pred)
cm_test = confusion_matrix(y_test, y_test_pred)

cm_train_df = pd.DataFrame(cm_train, index=class_names, columns=class_names)
cm_test_df = pd.DataFrame(cm_test, index=class_names, columns=class_names)

print("\nTrain Confusion Matrix (RF):")
print(cm_train_df)

print("\nTest Confusion Matrix (RF):")
print(cm_test_df)

#################################
# 8. Heatmaps
#################################
plt.figure(figsize=(10,8))
sns.heatmap(cm_train_df, annot=True, fmt="d", cmap="Blues")
plt.title("Train Confusion Matrix (RF)")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.show()

plt.figure(figsize=(10,8))
sns.heatmap(cm_test_df, annot=True, fmt="d", cmap="Greens")
plt.title("Test Confusion Matrix (RF)")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.show()

#################################
# 9. Precision & Recall
#################################
report_train = classification_report(y_train, y_train_pred, output_dict=True)
report_test = classification_report(y_test, y_test_pred, output_dict=True)

precision_recall_train = pd.DataFrame(report_train).transpose()[['precision','recall']]
precision_recall_test = pd.DataFrame(report_test).transpose()[['precision','recall']]

print("\nTrain Precision & Recall (RF):")
print(precision_recall_train)

print("\nTest Precision & Recall (RF):")
print(precision_recall_test)

# ===============================
# 10. Class-wise Accuracy Table
# ===============================

# Class-wise accuracy = diagonal / row sum
train_class_acc = cm_train.diagonal() / cm_train.sum(axis=1)
test_class_acc  = cm_test.diagonal()  / cm_test.sum(axis=1)

class_accuracy_df = pd.DataFrame({
    "Class": class_names,
    "Train Accuracy": train_class_acc,
    "Test Accuracy": test_class_acc
})

print("\nClass-wise Accuracy Table (RF):")
print(class_accuracy_df)

class_accuracy_df.set_index("Class").plot(kind="bar", figsize=(10,6))
plt.title("RF Class-wise Accuracy")
plt.ylabel("Accuracy")
plt.xticks(rotation=45)
plt.show()



####################### THE END #######################
# IU-International University of Applied Sciences
# Course Code: DLBAIPCV01
# Author: Gabriel Manu
# Matriculation ID: 9212512