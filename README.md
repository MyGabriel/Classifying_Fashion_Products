# Fashion-MNIST Classification Project  

## Project Overview  

This project explores image classification using the Fashion-MNIST dataset. The study includes:  
1. Dataset visualization and inspection.  
2. A Small Custom Convolutional Neural Network (CNN).  
3. A Random Forest (RF) classifier.  
4. Performance comparison and evaluation.  

The goal is to evaluate deep learning and machine learning approaches for the grayscale image  
classification.  

## Dataset

Fashion-MNIST is a grayscale image dataset consisting of:
+ 60,000 training images  
+ 10,000 test images  
+ 10 clothing categories  
+ Image size: 28x28 pixels  

## Dataset Visualization

The dataset was visualized using Matplotlib to:
+ Display image samples in batches 
+ Verify label correctness 
+ Inspect grayscale image structure 
+ Identify visually similar classes

Example visualization code structure:

    plt.figure(figsize=(8,8))
        for i in range(16):
        plt.subplot(4,4,i+1)
        plt.imshow(x_train[i], cmap='gray')
        plt.title(class_names[y_train[i]])
        plt.axis('off')
    
    plt.show()

## Small Custom CNN Model

This a is a three-layer convolutional neural network was implemented using TensorFlow/Keras.   
The approach was adopted from TensorFloe Core (2024) for CIFAR image classification.

### Architecture

+ Conv2D (32 filters) + ReLU
+ MaxPooling2D 
+ Conv2D (64 filters) + ReLU 
+ MaxPooling2D 
+ Conv2D (64 filters) + ReLU

**Flatten**
+ Dense (64 neurons) + ReLU
+ Dense (10 neurons) + Softmax

### Training Configuration
+ Optimizer: Adam.  
+ Loss Function: Sparse Categorical Crossentropy.  
+ Epochs: 10.  
+ Batch Size: Default (32).  

## Random Forest (RF) Model

### Data Preprocessing

+ Before training, the Fashion-MNIST images were preprocessed as follows:
+ Loaded using fashion_mnist.load_data().  
+ Pixel values normalized to the range [0, 1].  
+ Images flattened from 28 × 28 into 784-dimensional vectors.  

Flattening is necessary because Random Forest models do not process 2D spatial data directly;  
they require tabular feature vectors.

    x_train = x_train.reshape(60000, 28*28)
    x_test = x_test.reshape(10000, 28*28)

### Model Configuration

The Random Forest model was created using Scikit-learn with the following specifications:

    RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        n_jobs=-1,
        random_state=42
    )

### Parameter Details:

+ n_estimators = 200
The model uses 200 decision trees, increasing ensemble stability and predictive robustness.
+ max_depth = None
Trees are expanded until all leaves are pure or contain minimal samples, allowing full model complexity.
+ n_jobs = -1
Enables parallel processing using all available CPU cores to accelerate training.
+ random_state = 42
Ensures reproducibility of results.

## References

TensorFlow Core (2024) (httpe://www.tensorflow.org/tutorials/images/cnn)
Fashion-MNIST Dataset Paper (2017) from Zalando (https://github.com/zalandoresearch/fashion-mnist)

+ IU-International University of Applied Sciences.  
+ Course Code: DLBAIPCV01
+ Tutor: Gissel Velarde
+ Author: Gabriel Manu
+ Matriculation ID: 9212512