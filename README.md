# Variational Autoencoder (VAE): MNIST vs CIFAR-10 Comparison

## 📌 Overview
This project implements a Convolutional Variational Autoencoder (VAE) to compare performance on MNIST and CIFAR-10 datasets, analyzing how data complexity affects reconstruction and latent space learning.

---

## 🚀 Key Features
- CNN-based VAE
- MNIST vs CIFAR comparison
- Latent space visualization (PCA)
- Training loss comparison

---

## 📁 Project Structure
VAE/
│
├── mnist_vae.py
├── cifar_vae.py
│
└── results/
├── mnist_res.png
├── cifar_res.png
├── latent.png
├── mnist_loss.png
└── cifar_loss.png


---

## 🖼️ Results

### MNIST Reconstruction
![MNIST](results/mnist_res.png)

### CIFAR-10 Reconstruction
![CIFAR](results/cifar_res.png)

### Latent Space (PCA)
![Latent](results/latent.png)

### MNIST Loss
![MNIST Loss](results/mnist_loss.png)

### CIFAR Loss
![CIFAR Loss](results/cifar_loss.png)

---

## 🧠 Key Insights
- MNIST: Clear reconstructions due to low complexity  
- CIFAR-10: Blurry outputs showing VAE limitations  
- Demonstrates impact of dataset complexity on generative models  

---

## 🛠️ Tech Stack
Python, PyTorch, NumPy, Matplotlib, Scikit-learn  

---

## 📊 Conclusion
VAEs work well on simple datasets but struggle with complex real-world data like CIFAR-10.

---

## 🙌 Acknowledgement
Inspired by existing VAE implementations, extended with dataset comparison and analysis.

