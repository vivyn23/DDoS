# DDoS Detection Project for 5G Networks

This repository contains the work completed for my third-year undergraduate project focused on detecting Distributed Denial-of-Service (DDoS) attacks in simulated 5G network traffic.

---

## 1. Project Overview

The goal of this project was to explore computational methods for identifying malicious network flows (specifically ICMP, TCP SYN, and UDP floods) within a high-volume traffic environment mimicking 5G network conditions.

## 2. Methodology & Development Stages

The project involved two main phases:

### Phase 1: Benchmarking Classical Machine Learning Models

* Objective: Establish a performance baseline using traditional ML techniques.
* Models: K-Nearest Neighbors (KNN), Logistic Regression, Support Vector Machine (SVM), Naive Bayes, Random Forest, and Decision Trees were implemented and evaluated.
* Technologies: Python, Pandas, Scikit-learn, Matplotlib, Pickle.
* Code: The implementation and results for this phase can be found in the Jupyter Notebooks:
    * `icmp_attack.ipynb`
    * `tcp_syn_attack.ipynb`
    * `udp_attack.ipynb`
* Key Scripts: `train.py` and `test.py` contain functions for model training and prediction loading from saved `.sav` files.

### Phase 2: Investigation of Deep Learning Approaches (CNN)

* Objective: Explore the potential of Deep Learning, specifically Convolutional Neural Networks (CNNs), to improve detection accuracy by learning spatial patterns directly from network flow features.
* Architecture Design: A 1D-CNN architecture was designed to process the feature vectors representing network flows.
* Implementation: The code implementing this CNN architecture, designed during the project. 
  ( Due to data loss over time, the original training scripts and specific performance metrics for the fully trained CNN model from the third-year project are unavailable. This file represents the core architecture developed.)
  Technologies: Python, TensorFlow, Keras.

## 3. Analysis & Future Work

While benchmarking the classical ML models and architecting the CNN, I analyzed the limitations of purely spatial pattern recognition for DDoS detection. True DDoS attacks possess strong temporal characteristics (timing and sequence of packets). This led me to theorize that a more robust future solution would involve a **hybrid CNN-LSTM architecture** capable of learning both spatial features (the "what") and temporal dependencies (the "when") for superior real-time detection. This insight directly motivated my desire to pursue advanced studies in Data Science.

## 4. How to Use This Repository

1.  Explore the Jupyter Notebooks (`icmp_attack.ipynb`, `tcp_syn_attack.ipynb`, `udp_attack.ipynb`) to see the implementation and evaluation of the classical machine learning models.
2.  Review `cnn_architecture.py` to examine the 1D-CNN architecture designed during the project.
3.  A `requirements.txt` file is included, listing necessary Python libraries.

---
