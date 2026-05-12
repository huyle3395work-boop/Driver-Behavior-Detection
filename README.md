# Driver Behavior Detection System (CNN + LSTM)

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green)
![Status](https://img.shields.io/badge/Status-Active_Development-brightgreen)

## Project Overview
This project focuses on building a robust deep learning system to detect and classify complex driver behaviors in real-time (e.g., normal driving, using a mobile phone, drinking water). 

By combining **MobileNetV2** for spatial feature extraction and **LSTM** for temporal sequence analysis, the model effectively captures human actions across consecutive video frames.

## 🎯 Key Challenges Addressed
To ensure the model performs reliably in real-world driving environments, the custom dataset and preprocessing pipeline are designed to overcome:
- **Lighting Changes:** Adapting to bright daylight, shadows, and low-light cabin environments.
- **Occlusion:** Detecting actions even when hands or faces are partially blocked by the steering wheel.
- **Motion Blur:** Maintaining accuracy despite rapid hand movements or camera vibrations.

## ⚙️ Tech Stack & Architecture
- **Language:** Python
- **Computer Vision:** OpenCV (Data preprocessing, augmentation, real-time video capture)
- **Deep Learning Framework:** TensorFlow / Keras
- **Model Architecture:**
  - `MobileNetV2`: A lightweight Convolutional Neural Network (CNN) used to extract high-level features from individual frames efficiently.
  - `LSTM`: Recurrent neural network layer used to analyze the sequence of extracted features over time, understanding the context of the action.

## 📂 Project Structure (Simplified)
```text
📦 Driver-Behavior-Detection
 ┣ 📂 env_dms/              # Python Virtual Environment (Ignored in Git)
 ┣ 📜 .gitignore            # Files and folders to be ignored by Git
 ┣ 📜 best_model_chinhchu.keras # Trained model weights (Recommended to ignore if >100MB)
 ┣ 📜 main_demo.py          # Main entry point for real-time inference/demo
 ┣ 📜 train_local.py        # Script for local model training and data processing
 ┗ 📜 README.md             # Project documentation and overview