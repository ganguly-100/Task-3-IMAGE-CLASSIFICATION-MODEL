# Task-3-IMAGE-CLASSIFICATION-MODEL

*COMPANY*: CODTECH IT SOLUTIONS

*NAME*:GOPALUNI B N S K GANGULY 

*INTERN* ID:CT08DZ1451

*DOMAIN*:MACHINE LEARING

*DURATION*:8 WEEKS

*MENTOR*:NEELA SANTHOSH

*DESCRIPTION*:

This project documents the comprehensive process of developing, training, and evaluating a Convolutional Neural Network (CNN) for the task of image classification. The primary objective was to build a functional deep learning model capable of accurately categorizing images into one of ten predefined classes. The implementation was carried out using Python, leveraging the high-level Keras API within the TensorFlow framework, a leading industry-standard tool for machine learning. The project utilized the well-established CIFAR-10 dataset, providing a robust and standardized benchmark for model performance evaluation.

The initial and most critical phase of the project involved data loading and preprocessing. The CIFAR-10 dataset, conveniently integrated within the TensorFlow library, was loaded into the environment. This dataset comprises 60,000 32x32 pixel color images, equally distributed across ten distinct classes: 'airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', and 'truck'. The data is pre-split into a training set of 50,000 images and a test set of 10,000 images. A fundamental preprocessing step was applied to normalize the image data. The pixel values, originally in a range of 0 to 255, were scaled to a floating-point range of 0 to 1 by dividing each pixel by 255.0. This normalization is essential for optimizing the training process, as it ensures that the gradients managed by the optimizer are well-conditioned, leading to faster and more stable convergence.
<img width="3999" height="1178" alt="image" src="https://github.com/user-attachments/assets/09014050-ceb2-4dfe-9697-148b645c7c07" />
ollowing data preparation, the core architecture of the Convolutional Neural Network was constructed using the Keras Sequential API. The model design consists of two primary sections: a convolutional base for feature extraction and a dense classifier head. The convolutional base was built with a stack of Conv2D and MaxPooling2D layers. The architecture began with a Conv2D layer containing 32 filters of a 3x3 kernel size, tasked with learning low-level features like edges and textures. This was followed by a MaxPooling2D layer to downsample the feature map, providing a degree of translational invariance and reducing computational complexity. This pattern was repeated with two subsequent Conv2D layers, both utilizing 64 filters to learn progressively more complex and abstract features from the data.

Once the feature extraction was complete, a Flatten layer was introduced to transform the final 2D feature maps into a 1D vector. This crucial step serves as the bridge between the convolutional base and the classifier. The classifier head consisted of two Dense layers. The first was a fully-connected layer with 64 neurons and a ReLU activation function, responsible for learning non-linear combinations of the extracted features. The final output layer was a Dense layer with 10 neurons, corresponding to the ten image classes. This layer uses a softmax activation function (handled internally by the loss function configuration) to produce a probability distribution over the classes, indicating the model's confidence for each potential category.

The model was then compiled, configuring it for the training phase. The adam optimizer was selected for its adaptive learning rate capabilities, which make it efficient and well-suited for a wide range of problems. For the loss function, SparseCategoricalCrossentropy was chosen, as it is designed for multi-class classification tasks where the labels are provided as integers. The model's performance was monitored using the accuracy metric.

The training was executed over 10 epochs, where each epoch represents one complete pass over the training dataset. During this process, the model's performance was simultaneously evaluated on the unseen test data at the end of each epoch. This validation step is vital for monitoring the model's generalization capabilities and identifying potential overfitting. The entire training history, including accuracy and loss for both training and validation sets, was captured for post-training analysis.

Finally, a thorough performance evaluation was conducted on the test set after training was complete. The model's ability to classify unseen images was quantified, providing a definitive measure of its success. To gain deeper insight into the training dynamics, the captured history was visualized. Plots of accuracy and loss over the 10 epochs were generated for both the training and validation sets. These visualizations are critical for diagnosing the model's learning behavior, confirming a healthy trend where accuracy increases and loss decreases over time, and ensuring that the gap between training and validation performance remains minimal. This final analysis validated the success of the implemented architecture and training strategy in creating a competent image classifier.

*OUTPUT*:

<img width="1920" height="1020" alt="Sentiment Analysis with TF-IDF and Logistic Regression - Colab - Google Chrome 01-10-2025 01_05_39" src="https://github.com/user-attachments/assets/e7ccbcff-335f-4739-8f60-bffd6392d357" />

<img width="1920" height="1020" alt="Sentiment Analysis with TF-IDF and Logistic Regression - Colab - Google Chrome 01-10-2025 01_05_50" src="https://github.com/user-attachments/assets/9689c8b4-ea8c-4e85-b132-d12272d3731a" />

<img width="1920" height="1020" alt="Sentiment Analysis with TF-IDF and Logistic Regression - Colab - Google Chrome 01-10-2025 01_06_15" src="https://github.com/user-attachments/assets/50b31f19-c1e5-45fe-b471-f033649ff5ef" />

<img width="1920" height="1020" alt="Sentiment Analysis with TF-IDF and Logistic Regression - Colab - Google Chrome 01-10-2025 01_06_37" src="https://github.com/user-attachments/assets/89ec7b1b-5b23-4590-8911-ea3683473d9f" />

<img width="1920" height="1020" alt="Sentiment Analysis with TF-IDF and Logistic Regression - Colab - Google Chrome 01-10-2025 01_06_50" src="https://github.com/user-attachments/assets/56c0e8af-bde5-4d92-87ed-257038a43ced" />





