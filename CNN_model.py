## FILE: CNN_model.py

#################################
# 1. Import Libraries
#################################
import time
import numpy as np
import pandas as pd
import seaborn as sns
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.datasets import fashion_mnist


import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report


#################################
# 2. Load Dataset
#################################
#(x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()

# Normalize to [0,1]
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Add channel dimension (28,28) -> (28,28,1)
x_train = np.expand_dims(x_train, -1)
x_test = np.expand_dims(x_test, -1)

#################################
# 3. Create Validation Split
#################################
val_size = 6000

x_val = x_train[:val_size]
y_val = y_train[:val_size]

x_train_partial = x_train[val_size:]
y_train_partial = y_train[val_size:]

#################################
# 4. Build Small Custom CNN
#################################
model = keras.Sequential([

    layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(128, (3,3), activation='relu'),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])

#################################
# 5. Compile Model
#################################
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

#################################
# 6. Train Model (Record Time)
#################################
start_time = time.time()

history = model.fit(
    x_train_partial,
    y_train_partial,
    epochs=10,
    batch_size=64,
    validation_data=(x_val, y_val),
    verbose=1
)

end_time = time.time()
training_time = end_time - start_time

print(f"\nCNN Model Training Time: {training_time:.2f} seconds")

#################################
# 7. Evaluate Model
#################################
train_loss, train_acc = model.evaluate(x_train_partial, y_train_partial, verbose=0)
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)

print(f"\nCNN Train Accuracy: {train_acc:.4f}")
print(f"CNN Test Accuracy: {test_acc:.4f}")

#################################
# 8. Predictions
#################################
y_train_pred = np.argmax(model.predict(x_train_partial), axis=1)
y_test_pred = np.argmax(model.predict(x_test), axis=1)


#################################
# 9. Confusion Matrices
#################################
# Fashion-MNIST class names
class_names = [
    "T-shirt", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle Boot"
]

# Confusion matrices
cm_train = confusion_matrix(y_train_partial, y_train_pred)
cm_test = confusion_matrix(y_test, y_test_pred)

# Convert to DataFrame for readable tables
cm_train_df = pd.DataFrame(cm_train,
                           index=class_names,
                           columns=class_names)

cm_test_df = pd.DataFrame(cm_test,
                          index=class_names,
                          columns=class_names)

print("\nTrain Confusion Matrix (CNN):")
print(cm_train_df)

print("\nTest Confusion Matrix (CNN):")
print(cm_test_df)


#################################
# 9b. Heatmap Visualization
#################################
plt.figure(figsize=(10,8))
sns.heatmap(cm_train_df, annot=True, fmt="d", cmap="Blues")
plt.title("Train Confusion Matrix (CNN)")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.show()

plt.figure(figsize=(10,8))
sns.heatmap(cm_test_df, annot=True, fmt="d", cmap="Greens")
plt.title("Test Confusion Matrix (CNN)")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.show()

#################################
# 10. Precision & Recall
#################################
report_train = classification_report(y_train_partial, y_train_pred, output_dict=True)
report_test = classification_report(y_test, y_test_pred, output_dict=True)

# Convert to DataFrame for clean table
precision_recall_train = pd.DataFrame(report_train).transpose()[['precision','recall']]
precision_recall_test = pd.DataFrame(report_test).transpose()[['precision','recall']]

print("\nTrain Precision & Recall (CNN):")
print(precision_recall_train)

print("\nTest Precision & Recall (CNN):")
print(precision_recall_test)

#################################
# 11. Class-wise Accuracy Table
#################################

# Class-wise accuracy = diagonal / row sum
train_class_acc = cm_train.diagonal() / cm_train.sum(axis=1)
test_class_acc  = cm_test.diagonal()  / cm_test.sum(axis=1)

class_accuracy_df = pd.DataFrame({
    "Class": class_names,
    "Train Accuracy": train_class_acc,
    "Test Accuracy": test_class_acc
})

print("\nClass-wise Accuracy Table (CNN):")
print(class_accuracy_df)

class_accuracy_df.set_index("Class").plot(kind="bar", figsize=(10,6))
plt.title("CNN Class-wise Accuracy")
plt.ylabel("Accuracy")
plt.xticks(rotation=45)
plt.show()




####################### THE END #######################
# IU-International University of Applied Sciences
# Course Code: DLBAIPCV01
# Author: Gabriel Manu
# Matriculation ID: 9212512