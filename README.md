# planthealth-app
Web deployment engine for the PlantHealth AI mobile crop disease classification application. Built using Streamlit and TensorFlow to detect 38 leaf disease categories.

# PlantHealth AI Web Application

This repository contains the live web deployment engine for the PlantHealth AI agricultural monitoring tool. 

## 🚀 Project Overview
- **Objective:** Instant classification of 38 distinct crop leaf anomalies.
- **Framework:** Developed using Streamlit for the user interface and TensorFlow for deep learning inference.
- **Production Backend:** Loaded from the optimized transfer learning weights file (`plant_disease_model.h5`).

## 📁 Repository Contents
- `app.py`: The production Streamlit interface script.
- `plant_disease_model.h5`: Saved weight matrices from fine-tuned MobileNetV2 architecture.
- `requirements.txt`: Python package configurations required for cloud server deployment.
