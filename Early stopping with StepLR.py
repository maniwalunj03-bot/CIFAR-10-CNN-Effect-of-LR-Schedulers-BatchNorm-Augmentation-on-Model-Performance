# -*- coding: utf-8 -*-
"""
Created on Sat Nov 15 15:22:36 2025

@author: Manisha
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import torchvision
from torchvision.transforms import transforms
from torch.utils.data import random_split, DataLoader
import copy
import time
import torch.optim as optim

torch.manual_seed(0)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

data_dir = './data'
batch_size = 128
val_split = 0.1        # Fraction of train set used for validation
epochs = 50            # max epochs (early stopping usually stops earlier)
lr = 0.01
momentum = 0.9
weight_decay = 1e-4
patience = 5           # Early stopping patience (in epochs)
min_delta = 1e-4
save_path = "best_model.pth"

# Data 
transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.RandomRotation(10),
    transforms.ColorJitter(contrast=0.2,
                           hue=0.02,
                           saturation=0.2,
                           brightness=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.4914, 0.4822, 0.4465],
                         std=[0.2470, 0.2435, 0.2616]),
    transforms.RandomErasing(p=0.5)
    ])

full_train = torchvision.datasets.CIFAR10(
    root=data_dir,
    train=True,
    download=True, 
    transform=transform
    )

test_set = torchvision.datasets.CIFAR10(
    root=data_dir,
    train=False,
    download=True,
    transform=transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.4914, 0.4822, 0.4465],
                             std=[0.2470, 0.2435, 0.2616])
        ])
    )

# Split train ---> train + val
n_val = int(len(full_train) * val_split)
n_train = len(full_train) - n_val
train_set, val_set = random_split(full_train, [n_train, n_val],
                                  generator=torch.Generator().manual_seed(42))

train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                          num_workers=0, pin_memory=True)
val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=True,
                         num_workers=0, pin_memory=True)
test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=True,
                         num_workers=0, pin_memory=True)
print("Train Size: ", n_train, "Val Size: ", n_val, "Test Size: ", len(test_set))

# Model
class Simple_CNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64*16*16, 256)
        self.fc2 = nn.Linear(256, num_classes)
        self.dropout = nn.Dropout(0.4)
        
    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x
    
# Instantiate model
model = Simple_CNN().to(device)

# Train utilities
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum,
                      weight_decay=weight_decay)

# optional: scheduler to reduce lr on plateau (works well with early stopping)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.1)

def evaluate(model, loader):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            output = model(images)
            loss = criterion(output, labels)
            loss_sum += loss.item() * images.size(0)
            _, preds = output.max(1)
            total += labels.size(0)
            correct += preds.eq(labels).sum().item()
            
    return loss_sum/total, 100 * correct / total

# Early stopping
best_val_loss = np.inf
best_model_wts = copy.deepcopy(model.state_dict())
epochs_no_improve = 0
train_losses, val_losses, train_accs, val_accs = [], [], [], []
start_time = time.time()

for epoch in range(1, epochs+1):
    model.train()
    running_loss = 0.0
    running_correct = 0
    running_total = 0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        output = model(images)
        loss = criterion(output, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        _, preds = output.max(1)
        running_total += labels.size(0)
        running_correct += preds.eq(labels).sum().item()
        
    train_loss = running_loss / running_total
    train_acc = 100 * running_correct / running_total
    val_loss, val_acc = evaluate(model, val_loader)

    train_losses.append(train_loss)
    train_accs.append(train_acc)
    val_losses.append(val_loss)
    val_accs.append(val_acc)

    # Scheduler step (Moniter validation loss)
    scheduler.step()
    
    print(f"[Epoch {epoch}] TrainLoss: {train_loss:.4f} TrainAcc: {train_acc:.2f}% "
         f"| ValLoss: {val_loss:.4f} ValAcc: {val_acc:.2f}%")    
    
    # Check improvement
    if val_loss + min_delta < best_val_loss:
        best_val_loss = val_loss
        best_model_wts = copy.deepcopy(model.state_dict())
        epochs_no_improve = 0
        torch.save(best_model_wts, save_path)
        print(f"** Improved val loss. Model saved to {save_path}")
    else:
        epochs_no_improve += 1
        print(f"No improvement for {epochs_no_improve} epoch(s).")
        
    if epochs_no_improve >= patience:
        print(f"Early stopping triggered at {epoch} epochs (patience={patience}).")
        break

elapsed = time.time() - start_time
print(f"Training finished in {elapsed:.1f}s. Best val loss: {best_val_loss:.4f}.")

# Lad best weights
model.load_state_dict(best_model_wts)

# Final evaluation on test set
test_loss, test_acc = evaluate(model, test_loader)
print(f"Test Loss: {test_loss:.4f}, Test_acc: {test_acc:.4f}.")

# Plots
epochs_ran = list(range(1, len(train_losses) + 1))
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(epochs_ran, train_losses, label="Train Loss")
plt.plot(epochs_ran, val_losses, label="Validation Loss")
plt.axvline(len(epochs_ran), color='grey', linestyle='--')
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss Curve")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(epochs_ran, train_accs, label='Train Accuracy')
plt.plot(epochs_ran, val_accs, label='Validation Accuracy')
plt.xlabel("Epoch")
plt.ylabel("Accuracy %")
plt.title("Accuracy Curve")
plt.legend()
plt.tight_layout()
plt.show()  

