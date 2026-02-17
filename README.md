# 🫁 AI Medical Diagnosis Tool – Pneumonia Detection

A deep learning-based medical imaging system that detects pneumonia from chest X-ray images using EfficientNet and visualizes model decisions using Grad-CAM.

---

## 🚀 Project Overview

This project builds a binary image classifier to detect **Pneumonia vs Normal** chest X-ray images using:

- ✅ Transfer Learning (EfficientNetB0)
- ✅ Fine-Tuning
- ✅ Class Imbalance Handling
- ✅ Grad-CAM Explainability
- ✅ Streamlit Web Application

The model achieves strong validation performance and provides visual explanations to improve interpretability.

---

## 🧠 Model Architecture

Base Model:
- EfficientNetB0 (ImageNet pretrained)
- Final convolution layer: `top_conv`

Custom Head:
- GlobalAveragePooling2D
- BatchNormalization
- Dense(128, ReLU)
- Dropout(0.3)
- Dense(1, Sigmoid)

Loss Function:
- Binary Crossentropy

Optimizer:
- Adam

---

## 📊 Dataset

Dataset used:
- Chest X-Ray Images (Pneumonia)
- Two classes:
  - NORMAL
  - PNEUMONIA

Data augmentation applied:
- Rotation
- Zoom
- Horizontal flip

Class weights used to address imbalance.

---

## 📈 Model Performance

Example Results:

- Validation Accuracy: ~92%
- Validation Loss: ~0.21

---

## 🔥 Explainability with Grad-CAM

Grad-CAM is used to visualize which regions of the X-ray image influence the prediction.

Last convolutional layer used:
top_conv


Users can:

1. Upload a chest X-ray image
2. Receive probability prediction
3. View Grad-CAM heatmap overlay
4. See classification result (Normal / Pneumonia)

To run the app:
streamlit run app.py

---

## 📂 Project Structure
├── train.py # Model training
├── gradcam.py # Grad-CAM implementation
├── app.py # Streamlit app
├── pneumonia_model.keras # Saved model
├── Dataset/ # Chest X-ray dataset
└── README.md

---

## 📦 Requirements

- Python 3.13
- TensorFlow
- Streamlit
- NumPy
- Matplotlib
- scikit-learn
- Pillow

---

## 🎯 Key Learning Outcomes

- Transfer learning for medical imaging
- Handling class imbalance
- Debugging model collapse
- Implementing Grad-CAM
- Building AI deployment pipeline

---

## ⚠️ Disclaimer

This project is for educational and research purposes only.  
It is not intended for clinical diagnosis.
