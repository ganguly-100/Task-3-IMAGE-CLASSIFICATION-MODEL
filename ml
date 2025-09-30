# cnn_image_classification.py
# This script builds, trains, and evaluates a Convolutional Neural Network (CNN)
# for image classification using TensorFlow and the CIFAR-10 dataset.

import tensorflow as tf
from tensorflow.keras import datasets, layers, models
import matplotlib.pyplot as plt
import numpy as np

# --- 1. Load and Prepare the CIFAR-10 Dataset ---
print("--- Loading CIFAR-10 Dataset ---")
# The CIFAR-10 dataset is included in TensorFlow and consists of
# 60,000 32x32 color images in 10 classes, with 6,000 images per class.
# The data is already split into 50,000 training images and 10,000 test images.
(train_images, train_labels), (test_images, test_labels) = datasets.cifar10.load_data()

# Normalize pixel values to be between 0 and 1.
# Neural networks generally perform better with normalized data.
print("--- Preprocessing Data ---")
train_images, test_images = train_images / 255.0, test_images / 255.0

# Define the class names for CIFAR-10 for later visualization
class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

# Let's verify the data by plotting the first few images
plt.figure(figsize=(10,10))
for i in range(25):
    plt.subplot(5,5,i+1)
    plt.xticks([])
    plt.yticks([])
    plt.grid(False)
    plt.imshow(train_images[i])
    # The CIFAR labels happen to be arrays, which is why we need the extra index
    plt.xlabel(class_names[train_labels[i][0]])
plt.suptitle("Sample Images from CIFAR-10 Training Set")
plt.savefig('cifar10_sample.png')
print("Saved sample images to 'cifar10_sample.png'\n")


# --- 2. Build the Convolutional Neural Network (CNN) Model ---
print("--- Building the CNN Model ---")
# We will use a Sequential model, which is a linear stack of layers.

model = models.Sequential()

# Layer 1: Convolutional layer with 32 filters, 3x3 kernel size, and 'relu' activation.
# `input_shape` is required for the first layer.
model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)))
# Layer 2: Max pooling layer to downsample the feature map.
model.add(layers.MaxPooling2D((2, 2)))

# Layer 3: Second convolutional layer with 64 filters.
model.add(layers.Conv2D(64, (3, 3), activation='relu'))
# Layer 4: Second max pooling layer.
model.add(layers.MaxPooling2D((2, 2)))

# Layer 5: Third convolutional layer, also with 64 filters.
model.add(layers.Conv2D(64, (3, 3), activation='relu'))


# After the convolutional base, we flatten the 3D feature maps to 1D vectors.
model.add(layers.Flatten())

# Add Dense (fully-connected) layers for classification.
# Layer 6: Dense layer with 64 units and 'relu' activation.
model.add(layers.Dense(64, activation='relu'))
# Layer 7: Final output layer with 10 units (one for each class) and 'softmax' activation
# to get a probability distribution over the classes.
model.add(layers.Dense(10))

# Print a summary of the model architecture
print("Model Architecture Summary:")
model.summary()
print("\n")


# --- 3. Compile the Model ---
print("--- Compiling the Model ---")
# The compile step configures the model for training.
# `optimizer`: 'adam' is a good general-purpose optimizer.
# `loss`: `SparseCategoricalCrossentropy` is used because our labels are integers.
# `metrics`: We want to monitor the 'accuracy' of the model.
model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])


# --- 4. Train the Model ---
print("--- Training the Model ---")
# We train the model by calling the `fit` method.
# `epochs`: An epoch is one pass through the entire training dataset.
# `validation_data`: Data on which to evaluate the loss and any model metrics at the end of each epoch.
history = model.fit(train_images, train_labels, epochs=10,
                    validation_data=(test_images, test_labels))
print("Model training complete.\n")


# --- 5. Evaluate the Model's Performance ---
print("--- Evaluating Model Performance on Test Data ---")
test_loss, test_acc = model.evaluate(test_images,  test_labels, verbose=2)
print(f"\nTest accuracy: {test_acc:.4f}")
print(f"Test loss: {test_loss:.4f}\n")


# --- 6. Visualize Training History ---
# We can plot the training and validation accuracy/loss to see how the model performed over time.
print("--- Visualizing Training History ---")
plt.figure(figsize=(12, 5))

# Plot training & validation accuracy values
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(['Train', 'Test'], loc='upper left')

# Plot training & validation loss values
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(['Train', 'Test'], loc='upper left')

plt.tight_layout()
plt.savefig('training_history.png')
print("Saved training history plot to 'training_history.png'")
print("\n--- Script Finished ---")
