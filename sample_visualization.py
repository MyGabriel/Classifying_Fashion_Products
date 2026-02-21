# FILE: sample_visualization.py

#################################
# 1. Import Libraries
#################################
from __future__ import absolute_import, division, print_function
import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt

#print(tf.__version__)

#################################
# 2. Loading Fashion_MNIST
#################################
fashion_mnist = keras.datasets.fashion_mnist
(train_images, train_labels), (test_images, test_labels) = fashion_mnist.load_data()

#################################
# 3. Labeling image classes
#################################
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

train_images = train_images / 255.0
test_images = test_images / 255.0

###################################
# 4. A function to plot the Images
###################################
def show_sample(images, labels):
    plt.figure(figsize=(10,10))
    for i in range(25):
        plt.subplot(5,5,i+1)
        plt.xticks([])
        plt.yticks([])
        plt.grid(False)
        plt.imshow(images[i], cmap=plt.cm.binary)
        plt.xlabel(class_names[labels[i]])
    plt.show()

print("Sample of the Training Images")
show_sample(train_images, train_labels)

print("\n\nSample of the Training Images")
show_sample(test_images, test_labels)




####################### THE END #######################
# IU-International University of Applied Sciences
# Course Code: DLBAIPCV01
# Author: Gabriel Manu
# Matriculation ID: 9212512