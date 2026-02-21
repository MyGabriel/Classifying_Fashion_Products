# FILE: detail_visualization.py

#################################
# 1. Importing Libraries
#################################
import os
import imageio
from imageio import imread
from tensorflow.keras.datasets import fashion_mnist
import matplotlib.pyplot as plt
import numpy as np

################################
# 2. Load the dataset from Keras
################################
(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
print("Dataset loaded!")
print("Training images:", x_train.shape)
print("Test images:", x_test.shape)

################################
# 3. Labeling image classes
################################
class_names = ['T-shirt_top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle_boot']

################################
# 4. Base folder to save images
################################
base_folder = "fashion_photos"
os.makedirs(base_folder, exist_ok=True)

##############################################
# 5. Function to save images into class folders
##############################################
def save_images(images, labels, subset_name="train", max_per_class=50):
    class_counts = {i: 0 for i in range(10)}  # track saved images per class

    for i in range(len(images)):
        label = labels[i]

        # Skip if max images per class reached
        if class_counts[label] >= max_per_class:
            continue

        # Folder per class
        class_folder = os.path.join(base_folder, f"{subset_name}_{class_names[label]}")
        os.makedirs(class_folder, exist_ok=True)

        # Save image
        filename = os.path.join(class_folder, f"{i}_{class_names[label]}.png")
        imageio.imwrite(filename, images[i])

        class_counts[label] += 1

    print(f"{subset_name.capitalize()} images saved into class folders!")

####################################
# 7. Save training and test images
####################################
save_images(x_train, y_train, subset_name="train", max_per_class=50)
save_images(x_test, y_test, subset_name="test", max_per_class=20)

print("All done! You can now browse the images manually in the 'fashion_photos' folder.")

####################################
# 8. Open 36 image samples at once
####################################
base_folder = "fashion_photos"

# Gather all images from all class folders
all_images = []
for class_folder in os.listdir(base_folder):
    folder_path = os.path.join(base_folder, class_folder)
    if os.path.isdir(folder_path):
        files = sorted(os.listdir(folder_path))
        for f in files:
            all_images.append(os.path.join(folder_path, f))

batch_size = 36
num_images = len(all_images)
num_batches = int(np.ceil(num_images / batch_size))

for batch_idx in range(num_batches):
    plt.figure(figsize=(8, 8))
    start = batch_idx * batch_size
    end = min(start + batch_size, num_images)
    batch_images = all_images[start:end]

    for i, img_path in enumerate(batch_images):
        img = imread(img_path)
        plt.subplot(6, 6, i + 1)
        plt.imshow(img, cmap='gray')
        plt.axis('off')
        plt.title(os.path.basename(img_path).split('_')[1])

    plt.tight_layout()
    plt.show()

    if end < num_images:            #  Flips to next 36 image samples or end with q
        user_input = input("Press Enter to see the next 16 images...")
        if user_input.lower() == 'q':
            print("Exiting...")
            break





####################### THE END #######################
# IU-International University of Applied Sciences
# Course Code: DLBAIPCV01
# Author: Gabriel Manu
# Matriculation ID: 9212512