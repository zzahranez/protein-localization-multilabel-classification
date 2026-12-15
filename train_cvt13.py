#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch.nn as nn
import torch
import pandas as pd
from PIL import Image

# Model And Proceccor
from transformers import AutoModelForImageClassification, AutoImageProcessor, ResNetForImageClassification
# VGG16
# import timm

import os
import torch.optim as optim
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score


# In[2]:


print(f"MEMULAI.....")


# In[3]:


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f" Device Menggunakan : {device}")
num_labels = 14
print(f"Jumlah label yang digunakan: {num_labels}")


# In[4]:


SEED = 42
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED) 
import numpy as np
np.random.seed(SEED)
import random
random.seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


# In[5]:


print(f"Mengatur seed random number generator untuk reproducibility dengan SEED = {SEED}")


# ### **1.Load Architecture Dan Proceccor**

# #### **a. Cvt-13 Dan ResNet-50 From huggingface**

# In[6]:


model_cvt_13 = AutoModelForImageClassification.from_pretrained(
    "microsoft/cvt-13",
    ignore_mismatched_sizes=True,
    num_labels=num_labels,
)


image_processor_cvt_13 = AutoImageProcessor.from_pretrained(
    "microsoft/cvt-13", 
    do_normalize=False,
    use_fast=True
)


# In[7]:


print(f"CvT Dan Resnet From HuggingFace Selesai Dijalankan")


# #### **b. Pindahkan Device ke Cuda**

# In[8]:


print(f"Memindahkan CVT-13 ke {device}")
model_cvt_13.to(device)
print("Model CVT-13 berhasil dipindahkan ke device yang tersedia.")  


# ### **2. Mengubah Output Classiiernya**

# In[9]:


from torchvision import transforms
train_transform = transforms.Compose([
    transforms.RandomRotation(180),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
])


# In[10]:


print(f"Inisialisasi Augmentasi Selesai Dijalankan...")


# #### **3. Load Dataset**

# In[11]:


df_train = pd.read_csv("train.csv")
df_val = pd.read_csv("val.csv")
df_test = pd.read_csv("test.csv")


train_dir = "data/train"
test_dir = "data/test"
val_dir = "data/val"


# In[12]:


print(f"Load CSV Sebagai Rujukan Data Dan Directory Selesai Dijalankan...")


# In[13]:


from torch.utils.data import Dataset, DataLoader

class ProteinDataset(Dataset):
    def __init__(self, dataframe, img_dir, processor,transform=None, num_classes=14):
        self.df = dataframe
        self.img_dir = img_dir
        self.processor = processor
        self.transform = transform
        self.num_classes = num_classes

        self.label_map = {
            0: 0,   # Nucleoplasm
            1: 1,   # Nuclear membrane
            2: 2,   # Nucleoli
            3: 3,   # Nucleoli fibrillar center
            4: 4,   # Nuclear speckles
            5: 5,   # Nuclear bodies
            6: 6,   # Endoplasmic reticulum
            7: 7,   # Golgi apparatus
            11: 8,  # Intermediate filaments
            14: 9,  # Microtubules
            19: 10, # Centrosome
            21: 11, # Plasma membrane
            23: 12, # Mitochondria
            25: 13  # Cytosol
        }

    def __len__(self):
     
        return len(self.df)

    def showing_info(self):
  
        print(f"\t--- Data Information ---")
        print(50 * "=")
        print(f"Total Sampel Training : {len(self.df)}")
        print(f"Directory Gambar      : {self.img_dir}")
        print(f"Jumlah Kelas          : {self.num_classes}")
        print(50 * "=")
        print(f"\n")

    def show_sample_images(self, num_samples=4):
        plt.figure(figsize=(5, 5))
        sample_df = self.df.head(num_samples)

        for i, (idx, row) in enumerate(sample_df.iterrows()):
            img_id = row['Id']
            img_path = os.path.join(self.img_dir, f"{img_id}.png")
            
            if os.path.exists(img_path):
                img = Image.open(img_path)
                plt.subplot(2, 2, i + 1)
                plt.imshow(img)
                plt.title(f"ID: {img_id}\nTarget: {row['Target']}")
                plt.axis("off")
            else:
                print(f"File {img_id}.png tidak ditemukan!")

        plt.tight_layout()
        plt.show()
    
    

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_id = row['Id']
        img_path = os.path.join(self.img_dir, f"{img_id}.png")
        image = Image.open(img_path).convert("RGB")

        # 1. Jalankan Augmentasi (Rotation, Flip, dll)
        if self.transform:
            image = self.transform(image)
        
        # 2. Proceccor untuk preproceccing

        inputs = self.processor(image, return_tensors="pt")
        
        pixel_values = inputs['pixel_values'].squeeze(0) 
        
       # 3. Handle Label (Multi-label Hot Encoding)
        label_tensor = torch.zeros(self.num_classes)
        indices = [int(x) for x in str(row['Target']).split()]
        
        for i in indices:
            if i in self.label_map:
                mapped_idx = self.label_map[i]
                label_tensor[mapped_idx] = 1.

        return pixel_values, label_tensor


# In[14]:


print(f"Class Selesai Dijalankan...")


# # **CvT-13**

# ## **1. Load Dataset**

# #### **a. Train Dataset**

# In[15]:


train_dataset_cvt_13 = ProteinDataset(df_train, train_dir, image_processor_cvt_13, train_transform)
train_dataset_cvt_13.showing_info()


# #### **b. Val Dataset**

# In[16]:


val_dataset_cvt_13 = ProteinDataset(df_val, val_dir, image_processor_cvt_13)
val_dataset_cvt_13.showing_info()


# #### **c. Testing Dataset**

# In[17]:


test_dataset_cvt_13 = ProteinDataset(df_test, test_dir, image_processor_cvt_13)
test_dataset_cvt_13.showing_info()


# In[18]:


print(f"\n\nDataset Berhasil DiLoad.....")


# ### **2. Batching Dataset**

# In[19]:


train_dataloader_cvt_13 = DataLoader(
    train_dataset_cvt_13,
    batch_size=16,
    shuffle=True,
    # num_workers=2
)

val_dataloader_cvt_13 = DataLoader(
    val_dataset_cvt_13,
    batch_size=16,
    shuffle=False,
    # num_workers=2
)

test_dataloader_cvt_13 = DataLoader(
    test_dataset_cvt_13,
    batch_size=16,
    shuffle=True,
    # num_workers=2
)


# In[20]:


print(f"Dataset Berhasil Memasuki Data Loader....")


# ### **3. Inisialisasi Hyperparameter**

# In[21]:


from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import f1_score


# In[ ]:


optimizer_cvt = optim.Adam(model_cvt_13.parameters(), lr=5e-5)
loss_func = nn.BCEWithLogitsLoss()

epochs = 50


scaler = torch.amp.GradScaler("cuda")
# Untuk training dengan learning rate besar diawal kemudian kecil diakhir
scheduler = CosineAnnealingLR(optimizer_cvt, T_max=epochs)


# In[23]:


import os
if not os.path.exists("cvt_13"):
    os.mkdir("cvt_13")


# In[24]:


print(f"Optimizer : {optimizer_cvt}")
print(f"Loss Function : {loss_func}")
print(f"Number of Epochs : {epochs}")
print(f"Scaler : {scaler}")
print(f"Scheduler : {scheduler}")


# In[25]:


print(f"\nInisialisasi Huperparameter Selesai dijalankan")


# ### **4 Training Models**

# ### **a. Training**

# In[26]:


import time


# In[27]:


print("="*50)
print(f"\t\tMEMULAI TRAINING.....")
print("="*50)


# In[ ]:


best_val_loss = float('inf')
best_f1 = 0.0
threshold = 0.5

trains_loss = []
val_loss = []

train_f1_scores = []
val_f1_scores = []

for epoch in range(epochs):
    t0 = time.time()
    # --- PHASE 1: FORWARD PASS ---
    model_cvt_13.train() 
    running_loss = 0.0

    all_preds = []
    all_labels = []

    # Tampungan Training F1
    train_preds = []
    train_labels = []

    
    for images, labels in train_dataloader_cvt_13:
        images = images.to(device)
        labels = labels.to(device)

    # Menghapus Cache Gradien sebelumnya
        optimizer_cvt.zero_grad()
        
    # Memerintahkan GPU untuk menggunakann mixed preccsion (float16) untuk efisiensi memori dan kecepatan komputasi
        with torch.amp.autocast("cuda"):
    
    # Proses prediksi dan perhitungan loss 
            outputs = model_cvt_13(images).logits
            loss = loss_func(outputs, labels)

        probs = torch.sigmoid(outputs)
        preds = (probs > threshold).float()

        train_preds.append(preds.detach().cpu())
        train_labels.append(labels.detach().cpu())
        
    # --- PHASE 2: BACKWARD  PASS & OPTIMIZATION
        scaler.scale(loss).backward()
        scaler.step(optimizer_cvt)
        scaler.update()
        
        running_loss += loss.item()

    #Scheudler for big learning in early and step by step down th learning rate of one epoch 
    scheduler.step()

    avg_train_loss = running_loss / len(train_dataloader_cvt_13)

    # Menghitung Training Macro F1
    train_preds = torch.cat(train_preds)
    train_labels = torch.cat(train_labels)

    train_f1 = f1_score(
        train_labels.numpy(),
        train_preds.numpy(),
        average="macro"
    )

    trains_loss.append(avg_train_loss)
    train_f1_scores.append(train_f1)

    # --- PHASE 3: VALIDATION ---
    model_cvt_13.eval() 
    running_val_loss = 0.0
    
    # Matikan perhitungan gradien 
    with torch.no_grad():
        for val_images, val_labels in val_dataloader_cvt_13:
            val_images = val_images.to(device)
            val_labels = val_labels.to(device)
            
            with torch.amp.autocast("cuda"):
                val_outputs = model_cvt_13(val_images).logits
                v_loss = loss_func(val_outputs, val_labels)
            
            running_val_loss += v_loss.item()

            # MATRIX EVALUASI
            probs = torch.sigmoid(val_outputs)
            preds = (probs > threshold).float()
        
            all_preds.append(preds.cpu())
            all_labels.append(val_labels.cpu())
    
    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)

    accuracy = accuracy_score(all_labels.numpy(), all_preds.numpy())
    
    avg_val_loss = running_val_loss / len(val_dataloader_cvt_13)
    f1 = f1_score(
    all_labels.numpy(),
    all_preds.numpy(),
    average="macro"
    )

    val_loss.append(avg_val_loss)
    val_f1_scores.append(f1)
 
    print(f"Epoch [{epoch+1}/{epochs}]")
    print(f"  -> Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
    print(f"  -> F1 Score: {f1:.4f} | Accuracy: {accuracy:.4f}")
    print(f"  -> Train F1: {train_f1:.4f} | LR: {scheduler.get_last_lr()[0]:.2e}")
    print("-" * 30)

    if best_f1 < f1:
        best_f1 = f1
        torch.save(model_cvt_13.state_dict(), "cvt_13/best_f1_cvt13.pth")
        print(20*"=")
        print("--> Model dengan F1 Score terbaik disimpan")
        print(20*"=")

    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model_cvt_13.state_dict(), "cvt_13/best_cvt13.pth")
        print(20*"=")
        print("--> Model loss terendah terbaik disimpan")
        print(20*"=")

# Check Point
    print(f" time epoch -> : {(time.time()-t0)/60:.1f} menit")
    torch.save({"epoch": epoch, "model": model_cvt_13.state_dict(),
            "optimizer": optimizer_cvt.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(), "best_f1": best_f1,
            "best_val_loss": best_val_loss,
            "trains_loss": trains_loss, "val_loss": val_loss,
            "train_f1_scores": train_f1_scores, "val_f1_scores": val_f1_scores},
           "cvt_13/last_checkpoint.pth")


# In[29]:


print("")
print("="*50)
print(f"\t\tTRAINING SELESAI.....")
print("="*50)


# ### **Plot Hasil Training**

# In[30]:


os.makedirs("cvt_13/plot", exist_ok=True)


# #### **a. Training Loss And Val Loss Plot**

# In[31]:


plt.Figure(figsize=(10, 5))

plt.plot(
    range(1, len(trains_loss) + 1),
    trains_loss,
    label="Training Loss",
    marker="o"
)

plt.plot(
    range(1, len(val_loss) + 1),
    val_loss,
    label="Validation Loss",
    marker="o"
)

plt.title("Training and Validation Loss - CvT-13")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("cvt_13/plot/Training And Validation Loss.png")
plt.close()


# In[32]:


print(f"Plot berhasil disimpan")


# #### **b. Training Loss And Val Loss Plot**

# In[33]:


plt.Figure(figsize=(10, 5))

plt.plot(
    range(1, len(train_f1_scores) + 1),
    train_f1_scores,
    label="Training F1 Score",
    marker="o"
)

plt.plot(
    range(1, len(val_f1_scores) + 1),
    val_f1_scores,
    label="Validation F1 Score",
    marker="o"
)

plt.title("Training and Validation F1 Score - CvT-13")
plt.xlabel("Epoch")
plt.ylabel("F1 Score")

plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("cvt_13/plot/Training And Validation F1 Score.png")
plt.close()


# In[34]:


print(f"Plot berhasil disimpan")


# ### **5. Evaluasi Models**

# #### **a. Inisialisasi Package And Evaluation Reqruitments**

# In[35]:


from sklearn.metrics import precision_score, recall_score
import seaborn as sns
from sklearn.metrics import multilabel_confusion_matrix, classification_report


# In[36]:


class_names = [
    "Nucleoplasm",               # 0
    "Nuclear membrane",          # 1
    "Nucleoli",                  # 2
    "Nucleoli fibrillar center", # 3
    "Nuclear speckles",          # 4
    "Nuclear bodies",            # 5
    "Endoplasmic reticulum",     # 6
    "Golgi apparatus",           # 7
    "Intermediate filaments",    # 8
    "Microtubules",              # 9
    "Centrosome",                # 10
    "Plasma membrane",           # 11
    "Mitochondria",              # 12
    "Cytosol",                   # 13
]


# #### **a. Best Model**

# In[ ]:


model_cvt_13.load_state_dict(torch.load("cvt_13/best_cvt13.pth"))
print  ("Model terbaik berhasil dengan loss terkecil dimuat untuk evaluasi akhir.")


# In[38]:


model_cvt_13.to(device)


# In[39]:


model_cvt_13.eval()
all_preds = []
all_labels = []

with torch.no_grad():
        
        for test_images, test_labels in test_dataloader_cvt_13:
            test_images = test_images.to(device)
            outputs = model_cvt_13(test_images).logits
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).float()
        
            all_preds.append(preds.cpu())
            all_labels.append(test_labels.cpu())

all_preds = torch.cat(all_preds)
all_labels = torch.cat(all_labels)

# Hitung metrik
test_accuracy =  accuracy_score(all_labels.numpy(), all_preds.numpy())
test_f1 = f1_score(all_labels.numpy(), all_preds.numpy(), average="macro")
test_precision = precision_score(all_labels.numpy(), all_preds.numpy(), average="macro")
test_recall = recall_score(all_labels.numpy(), all_preds.numpy(), average="macro")

print(f"Test Accuracy: {test_accuracy:.4f}")
print(f"Test F1-Score: {test_f1:.4f}")
print(f"Test Precision (macro): {test_precision:.4f}")
print(f"Test Recall (macro): {test_recall:.4f}")


# In[ ]:


print(f"\nEvaluasi untuk BEST MODEL selesai dijalankan...")


# In[ ]:


y_true = all_labels.numpy()
y_pred = all_preds.numpy()

mcm = multilabel_confusion_matrix(y_true, y_pred)  # shape: (14, 2, 2)

fig, axes = plt.subplots(4, 4, figsize=(16, 14))
axes = axes.ravel()

for i, (cm, name) in enumerate(zip(mcm, class_names)):
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=["Negative", "Positive"], yticklabels=["Negative", "Positive"],
        ax=axes[i]
    )
    axes[i].set_title(name)
    axes[i].set_xlabel("Predicted")
    axes[i].set_ylabel("Actual")


for j in range(len(class_names), len(axes)):
    axes[j].axis("off")

plt.suptitle("Multilabel Confusion Matrix per Class - BEST MODEL", fontsize=16)
plt.tight_layout()
plt.savefig("cvt_13/plot/Multilabel Confusion Matrix Best_Model.png")
plt.close()


# In[ ]:


print(f"\nConfusion Matrix BEST MOLEL disimpan...")


# #### **b. Best F1 Scores**

# In[ ]:


model_cvt_13.load_state_dict(torch.load("cvt_13/best_f1_cvt13.pth"))
print  ("Model dengan BEST F1 terbaik berhasil dimuat untuk evaluasi akhir.")


# In[44]:


model_cvt_13.to(device)


# In[45]:


model_cvt_13.eval()
all_preds = []
all_labels = []

with torch.no_grad():
        
        for test_images, test_labels in test_dataloader_cvt_13:
            test_images = test_images.to(device)
            outputs = model_cvt_13(test_images).logits
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).float()
        
            all_preds.append(preds.cpu())
            all_labels.append(test_labels.cpu())

all_preds = torch.cat(all_preds)
all_labels = torch.cat(all_labels)

# Hitung metrik
test_accuracy =  accuracy_score(all_labels.numpy(), all_preds.numpy())
test_f1 = f1_score(all_labels.numpy(), all_preds.numpy(), average="macro")
test_precision = precision_score(all_labels.numpy(), all_preds.numpy(), average="macro")
test_recall = recall_score(all_labels.numpy(), all_preds.numpy(), average="macro")

print(f"Test Accuracy: {test_accuracy:.4f}")
print(f"Test F1-Score: {test_f1:.4f}")
print(f"Test Precision (macro): {test_precision:.4f}")
print(f"Test Recall (macro): {test_recall:.4f}")


# In[ ]:


print(f"\nEvaluasi model BEST F1 selesai...")


# In[ ]:


y_true_F1 = all_labels.numpy()
y_pred_F1 = all_preds.numpy()

mcm_f1 = multilabel_confusion_matrix(y_true_F1, y_pred_F1)  

fig, axes = plt.subplots(4, 4, figsize=(16, 14))
axes = axes.ravel()

for i, (cm, name) in enumerate(zip(mcm_f1, class_names)):
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=["Negative", "Positive"], yticklabels=["Negative", "Positive"],
        ax=axes[i]
    )
    axes[i].set_title(name)
    axes[i].set_xlabel("Predicted")
    axes[i].set_ylabel("Actual")

# Sembunyikan subplot kosong (16 - 14 = 2)
for j in range(len(class_names), len(axes)):
    axes[j].axis("off")

plt.suptitle("Multilabel Confusion Matrix per Class - BEST F1", fontsize=16)
plt.tight_layout()
plt.savefig("cvt_13/plot/Multilabel Confusion Matrix Best_F1.png")
plt.close()


# In[ ]:


print(f"\nConfusion Matrix best BEST F1 selesai...")

