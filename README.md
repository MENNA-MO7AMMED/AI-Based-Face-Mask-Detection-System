# 😷 AI-Based Face Mask Detection System

An AI-powered desktop application that detects whether a person is wearing a face mask using Deep Learning and Computer Vision techniques. The model was developed and trained using **Google Colab**, then integrated into a **Python Tkinter desktop application** that supports both image upload and real-time webcam detection.

---

# 📌 Overview

The Face Mask Detection System was developed to automatically classify whether a detected face is wearing a protective mask or not.

The application combines Deep Learning with Computer Vision to provide fast and accurate predictions through an intuitive desktop interface.

Users can either upload an image or use their webcam for real-time mask detection.

---

# ✨ Features

- 🤖 Deep Learning-based face mask classification
- 📷 Real-time webcam detection
- 🖼 Upload and analyze images
- 📊 Confidence score for every prediction
- 🎨 Modern Tkinter graphical user interface
- ⚡ Fast prediction using a trained CNN model
- 💻 Easy-to-use desktop application

---

# 🖥 GUI Preview

## Main Interface

- Modern dark-themed desktop interface
- Control panel for system interaction
- Live prediction window
- Real-time prediction status
- Confidence score display

### Available Controls

- ▶ Start Camera
- ⏹ Stop Camera
- 📂 Upload Image

---

# 🧠 How It Works

1. Capture an image from the webcam or upload an existing image.
2. Detect the face using OpenCV.
3. Preprocess the detected face.
4. Pass the image to the trained Deep Learning model.
5. Predict one of two classes:

- 😷 Mask Detected
- ❌ No Mask Detected

6. Display the prediction with its confidence score.

---

# 🏗 Project Structure

```
AI-Based-Face-Mask-Detection/
│
├── dataset/
│   ├── with_mask/
│   └── without_mask/
│
├── model/
│   └── face_mask_model.keras
│
├── gui.py
├── train.py
├── predict.py
├── requirements.txt
├── README.md
└── assets/
```

---

# 🛠 Technologies Used

### Programming Language

- Python

### Deep Learning

- TensorFlow
- Keras

### Computer Vision

- OpenCV

### GUI

- Tkinter

### Development Environment

- Google Colab

### Libraries

- NumPy
- Pillow
- Matplotlib

---

# 🎯 Model Development

The deep learning model was developed and trained using **Google Colab**.

The workflow included:

- Data preprocessing
- Image augmentation
- CNN model training
- Model evaluation
- Exporting the trained model
- Integrating the model into the desktop application

---

# 📂 Dataset

The project uses the Face Mask Detection Dataset containing two classes:

- With Mask
- Without Mask

Dataset Source:

https://github.com/prajnasb/observations

---


# 📖 Usage

### Webcam Detection

1. Click **Start Camera**
2. Allow camera access
3. The system will continuously detect faces
4. Predictions appear in real time

---

### Image Detection

1. Click **Upload Image**
2. Select an image
3. Wait for prediction
4. View the classification and confidence score

---

# 📊 Prediction Output

The application displays:

- Detection Result
- Confidence Score
- Uploaded or Live Image
- Real-time Status



---

# 💼 My Contributions

- Developed and trained the Deep Learning model using Google Colab.
- Prepared and preprocessed the dataset.
- Integrated the trained model into a desktop application.
- Designed and implemented the graphical user interface using Tkinter.
- Implemented real-time webcam detection using OpenCV.
- Added image upload functionality.
- Displayed prediction confidence and detection status.
- Tested and improved the overall user experience.

---

# 🔮 Future Improvements

- Multiple face detection
- Video file detection
- Face recognition integration
- Mobile application deployment
- Cloud deployment
- Improved model accuracy

---


# 👩‍💻 Author

**Menna Mohamed**

Developed using ❤️ with Python, TensorFlow, OpenCV, Tkinter, and Google Colab.
