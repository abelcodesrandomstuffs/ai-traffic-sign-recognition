# 🚦 AI Traffic Sign Recognition & Voice Assistant System


![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-red?logo=streamlit)
![MobileNetV2](https://img.shields.io/badge/Model-MobileNetV2-purple)
An AI-powered driver assistance application that recognizes traffic signs from **images**, **videos**, and **live webcam feeds** using **MobileNetV2 Transfer Learning**. The system provides real-time predictions, voice guidance, and AI-generated explanations using **Google Gemini** through an interactive **Streamlit** web application.

---

## 📖 Overview

This project demonstrates how Deep Learning, Computer Vision, and Generative AI can be combined to build an intelligent traffic sign recognition system.

The application supports multiple input sources and provides:

- Traffic sign classification using a trained MobileNetV2 model
- Real-time webcam detection
- Video file analysis
- Voice guidance using Text-to-Speech
- AI-generated explanations using Google Gemini
- Interactive Streamlit interface

---

## ✨ Features

- 🚦 Traffic Sign Recognition using MobileNetV2
- 🖼️ Image Upload Detection
- 🎥 Video Upload Detection
- 📷 Live Webcam Detection
- 🤖 AI Explanation using Google Gemini
- 🔊 Voice Guidance (Text-to-Speech)
- 📊 Confidence Score Visualization
- 📈 Training Accuracy & Loss Graphs
- 📉 Confusion Matrix Visualization
- 🌐 Interactive Streamlit Web Application

---

## 🛠️ Tech Stack

### Programming Language

- Python

### Deep Learning

- TensorFlow
- Keras
- MobileNetV2 (Transfer Learning)

### Computer Vision

- OpenCV
- Pillow (PIL)

### Web Framework

- Streamlit

### AI Integration

- Google Gemini API

### Libraries

- NumPy
- Matplotlib
- scikit-learn
- pyttsx3

---

## 🧠 Model Architecture

| Component | Details |
|----------|---------|
| Model | MobileNetV2 |
| Learning Method | Transfer Learning |
| Framework | TensorFlow / Keras |
| Input Size | 224 × 224 RGB |
| Classes | Stop, No Entry, Pedestrian Crossing |

The MobileNetV2 model was fine-tuned for traffic sign classification to provide fast and efficient inference suitable for real-time applications.

---

## 📊 Results

The repository includes:

- ✅ Trained MobileNetV2 Model
- 📈 Training Accuracy & Loss Curves
- 📉 Confusion Matrix
- 🎥 Video Detection
- 📷 Live Webcam Detection
- 🤖 AI Explanations
- 🔊 Voice Guidance

---
## 📸 Screenshots

### 🏠 Home Page

![Home](assets/home.png)

### 🚦 Prediction Result

![Prediction](assets/prediction.png)

### 📊 Analysis Page

![Analysis](assets/analysis.png)

### 🎥 Video Upload

![Video Upload](assets/video_upload.png)

### 📷 Live Webcam

![Live Webcam](assets/live_webcam.png)

### 📈 Training Curves

![Training Curves](assets/training_graph.png)

### 📉 Confusion Matrix

![Confusion Matrix](assets/confusion_matrix.png)

## 📂 Project Structure

```text
traffic_sign_project/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
├── .env.example
│
├── assets/
│   ├── home.png
│   ├── prediction.png
│   ├── training_graph.png
│   └── confusion_matrix.png
│
├── dataset/
├── models/
└── src/
```

---

## ⚙️ Installation

### Clone the repository

```bash
git clone https://github.com/abelcodesrandomstuffs/ai-traffic-sign-recognition.git
```

### Move into the project

```bash
cd ai-traffic-sign-recognition
```

### Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🔑 Environment Variables

Create a `.env` file in the project root.

```env
GEMINI_API_KEY=YOUR_GEMINI_API_KEY
```

Replace `YOUR_GEMINI_API_KEY` with your own Google Gemini API key.

---

## ▶️ Usage

Run the Streamlit application:

```bash
streamlit run app.py
```

Then open the local Streamlit URL displayed in your terminal.

---

## 🚀 Future Improvements

- Support additional traffic sign classes
- Improve real-time detection speed
- Deploy on Streamlit Community Cloud
- Support multilingual voice guidance
- Add object detection for multiple traffic signs

---

## 👨‍💻 Author

**Abel Koshy Alex**

Computer Science Student

Interested in:

- Artificial Intelligence
- Deep Learning
- Computer Vision
- Machine Learning