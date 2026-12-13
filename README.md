# 🫁 Pneumonia Detection Using Deep Learning

## 📌 Project Overview

This project is a Computer Vision application that detects pneumonia from chest X-ray images using Deep Learning.

The system classifies chest X-ray images into two categories:
- **NORMAL**
- **PNEUMONIA**

The project uses a ResNet50-based model with Transfer Learning and provides a simple interactive web application built with Streamlit.

## 📂 Dataset

The project uses a Chest X-ray dataset from Kaggle containing two classes:
- NORMAL
- PNEUMONIA

**Dataset Link:** [Chest X-Ray Images (Pneumonia) - Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia/data)

The dataset is divided into:
- Training Set
- Validation Set
- Testing Set

## ⚙️ Data Preprocessing

The following preprocessing steps are applied:
1. Convert images to grayscale.
2. Resize images to 150 × 150 pixels.
3. Normalize pixel values to the range [0, 1].
4. Split the dataset into training, validation, and testing sets.

## 🧠 Model Architecture

- **Model:** ResNet50
- **Approach:** Deep Learning
- **Technique:** Transfer Learning
- **Task:** Binary Image Classification

The model predicts the probability of an image belonging to the PNEUMONIA class and uses a decision threshold to determine the final prediction.

🧠 Trained Model

Download the trained ResNet50 model:

**Download ResNet50 Model** [ResNet50_Model](https://drive.google.com/file/d/1RxINaf1Ekpx8rJ7FQA33a78Z4vh1eDmB/view?usp=sharing)

## 📊 Model Evaluation

The model is evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Classification Report

These metrics help evaluate the model's classification performance on unseen test images.

## 📈 Visualization

The project includes visualizations to make the results easier to understand, including:
- Training and evaluation visualizations.
- Confusion Matrix.
- Classification performance metrics.
- Prediction probability charts.

## 🖥️ Graphical User Interface (GUI)

A web-based interface is developed using **Streamlit**.

The application allows users to:
1. Upload a chest X-ray image (JPG, JPEG, or PNG).
2. Validate the uploaded image.
3. Apply the required preprocessing steps.
4. Pass the image to the trained ResNet50 model.
5. Display the predicted class (NORMAL or PNEUMONIA).
6. Show prediction probabilities and interactive visualizations.


🎥 Project Demo & Explanation

Watch the project presentation and demonstration, including:  
-Project overview and objectives.  
-Dataset and preprocessing steps.  
-Model architecture and training.  
-Model evaluation and results.  
-Running the Streamlit application.  
-Uploading an X-ray image and displaying predictions.  

 **Watch Project Demo** [Project_Demo](https://drive.google.com/file/d/13nIE94rX7vo0KNb5Q76V0qeqwfZQqJBU/view?usp=sharing)

## 🛠️ Technologies Used

- Python
- TensorFlow / Keras
- ResNet50
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Streamlit
- Pillow (PIL)

## 🎯 Project Objective

The main objective is to demonstrate the application of Deep Learning and Computer Vision in medical image classification and build a simple interactive tool for analyzing chest X-ray images.

## ⚠️ Disclaimer

This project is developed for educational and academic purposes only. It is not a medical device and should not be used as a substitute for professional medical diagnosis.
