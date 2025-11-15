# CIFAR-10-CNN-Effect-of-LR-Schedulers-BatchNorm-Augmentation-on-Model-Performance
A comparative study on how learning rate scheduling (ReduceLROnPlateau vs StepLR), Batch Normalization, data augmentation intensity, weight decay, and early stopping influence the accuracy of a small CNN on the CIFAR-10 dataset.
# 📌 CIFAR-10 CNN: LR Scheduler, Regularization & Augmentation Study

This project compares **two CNN training strategies** on the CIFAR-10 dataset to understand how **learning rate schedulers**, **BatchNorm**, **data augmentation**, and **regularization strength** affect model accuracy.

The goal is to show that **training strategy matters as much as architecture**, even when both models use the same small 2-layer CNN backbone.

---

# 🚀 Experiment Overview

We trained two models with identical architectures but different training setups:

### 🔵 **Model A — Simple CNN + ReduceLROnPlateau**
- 2-layer CNN  
- No BatchNorm  
- Light augmentation  
- Dropout = 0.3  
- SGD + Momentum  
- **ReduceLROnPlateau (patience=2)**  
- No early stopping  

**✅ Test Accuracy: 79.94%**  
**🔥 Test Loss: 0.5876**

---

### 🟣 **Model B — Heavy Regularization + StepLR + Early Stopping**
- Same 2-layer CNN  
- BatchNorm added  
- Heavy augmentation (Crop + Flip + ColorJitter + RandomErasing)  
- Dropout = 0.4  
- Weight Decay = 1e-4  
- **StepLR (step_size=10, gamma=0.5)**  
- Early Stopping (patience=5)

**📉 Test Accuracy: ~72–74%**  

---

# 📊 Why Model A Outperformed Model B

### ✔ ReduceLROnPlateau adapts learning rate **based on validation performance**,  
while StepLR decreases LR **even if the model is still learning**.

### ✔ Heavy augmentation + BatchNorm + high dropout + weight decay  
= **too much regularization** for a small CNN.

### ✔ Early stopping interrupted convergence.

> 👉 **Same architecture — 7–8% performance gap — just due to training strategy.**

---

# 🧠 Key Learnings

- Learning Rate Scheduler selection dramatically affects small CNN performance.
- More regularization is **not always better**.
- StepLR works best for **larger/deeper networks**.
- ReduceLROnPlateau is a strong default choice for small models.
- Balanced augmentation improves generalization more than aggressive augmentation.

---

# 📁 Repository Structure
├── model_simple_plateau.py # Model A
├── model_heavy_steplr.py # Model B
├── train.py # Training loop
├── utils.py # Helper functions (metrics, plotting)
├── plots/ # Accuracy & Loss curves
└── best_model.pth # Best checkpoint


---

# 🔧 Technologies Used
- PyTorch  
- Torchvision  
- CIFAR-10 dataset  
- Matplotlib  
- NumPy  

---

# 🏁 Results Summary

| Model | LR Scheduler | Regularization | Test Accuracy |
|-------|--------------|----------------|----------------|
| **A (Baseline Improved)** | ReduceLROnPlateau | Light | **79.94%** |
| **B (Heavy Reg.)** | StepLR | Strong | ~72–74% |

---

# 📢 Future Work
- Try **Cosine Annealing** + **Warm Restarts**  
- Add **4-layer CNN** or **VGG11**  
- Test optimizers: AdamW, Ranger  
- Hyperparameter tuning (Optuna)

---

# 🤝 Contributions
Feel free to open issues or pull requests if you'd like to extend the experiments.

---

# ⭐ Show your support
If you find this comparison useful, please consider giving the repository a ⭐ on GitHub!
