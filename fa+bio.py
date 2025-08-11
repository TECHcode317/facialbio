
!pip install cryptography matplotlib scikit-learn


import torch, random
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
from cryptography.hazmat.primitives.asymmetric import dh
from cryptography.hazmat.backends import default_backend
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw


transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])
celeba = datasets.CelebA(root='./data', split='train', target_type='identity', transform=transform, download=True)
subset_size = 1000
celeba_subset = torch.utils.data.Subset(celeba, list(range(subset_size)))
train_loader = DataLoader(celeba_subset, batch_size=32, shuffle=True)


class LightCNN(nn.Module):
    def __init__(self):
        super(LightCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, 3)
        self.conv2 = nn.Conv2d(16, 32, 3)
        self.fc1 = nn.Linear(32*14*14, 64)

    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.conv2(x), 2))
        x = x.view(x.size(0), -1)
        return self.fc1(x)


class BiometricModel(nn.Module):
    def __init__(self):
        super(BiometricModel, self).__init__()
        self.resnet = models.resnet18(pretrained=False)
        self.resnet.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        self.resnet.fc = nn.Identity()
        self.lightcnn = LightCNN()
        self.fc = nn.Linear(512 + 64, 10)

    def forward(self, x):
        f_res = self.resnet(x)
        f_cnn = self.lightcnn(x)
        features = torch.cat((f_res, f_cnn), dim=1)
        out = self.fc(features)
        return out, features


def simulate_elgamal(features):
    noise = torch.randn_like(features) * 0.01
    return features + noise


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = BiometricModel().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

losses = []
model.train()
for epoch in range(3): 
    epoch_loss = 0
    for img, lbl in train_loader:
        img, lbl = img.to(device), lbl.to(device)
        out, _ = model(img)
        loss = criterion(out, lbl)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    avg_loss = epoch_loss / len(train_loader)
    losses.append(avg_loss)
    print(f"Epoch {epoch+1}, Loss: {avg_loss:.4f}")


model.eval()
features = []
labels = []
with torch.no_grad():
    for img, lbl in train_loader:
        img = img.to(device)
        _, feat = model(img)
        encrypted = simulate_elgamal(feat)
        features.append(encrypted.cpu())
        labels.extend(lbl.numpy())
features = torch.cat(features).numpy()
labels = np.array(labels)
sim_matrix = cosine_similarity(features)


plt.figure(figsize=(6,4))
plt.plot(losses, marker='o')
plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.show()

pca = PCA(n_components=2)
reduced = pca.fit_transform(features)
plt.figure(figsize=(6,6))
for i in range(10):
    idx = labels == i
    plt.scatter(reduced[idx, 0], reduced[idx, 1], label=f'Person {i}', alpha=0.6)
plt.title("Feature Space Projection (PCA)")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(6,5))
plt.imshow(sim_matrix, cmap='viridis')
plt.colorbar(label="Cosine Similarity")
plt.title("Similarity Matrix")
plt.show()

same_scores, diff_scores = [], []
for i in range(len(labels)):
    for j in range(i+1, len(labels)):
        if labels[i] == labels[j]:
            same_scores.append(sim_matrix[i][j])
        else:
            diff_scores.append(sim_matrix[i][j])

plt.figure(figsize=(6,4))
plt.hist(same_scores, bins=20, alpha=0.7, label='Same Identity')
plt.hist(diff_scores, bins=20, alpha=0.7, label='Different Identities')
plt.xlabel("Cosine Similarity")
plt.ylabel("Frequency")
plt.title("Matching Score Distribution")
plt.legend()
plt.grid(True)
plt.show()


fig, axes = plt.subplots(1, 5, figsize=(12,3))
for i in range(5):
    img, lbl = celeba_subset[i]
    axes[i].imshow(img.squeeze(), cmap='gray')
    axes[i].set_title(f'Label: {lbl}')
    axes[i].axis('off')
plt.suptitle("CelebA Face Images")
plt.show()


def visualize_access_decision(image_tensor, label, access_granted=True):
    img = image_tensor.squeeze().numpy()
    img = (img * 0.5) + 0.5
    img = (img * 255).astype(np.uint8)
    pil_img = Image.fromarray(img)
    draw = ImageDraw.Draw(pil_img)
    color = 'green' if access_granted else 'red'
    text = 'Access Granted' if access_granted else 'Access Denied'
    draw.rectangle([5, 5, 59, 59], outline=color, width=2)
    draw.text((8, 8), text, fill=color)
    plt.imshow(pil_img, cmap='gray')
    plt.title(f'Label: {label}')
    plt.axis('off')
    plt.show()


for i in range(4):
    img, lbl = celeba_subset[i]
    visualize_access_decision(img, lbl, access_granted=(i % 2 == 0))
