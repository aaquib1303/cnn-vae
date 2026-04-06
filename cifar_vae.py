import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torchvision.datasets import CIFAR10
from torch.utils.data import DataLoader
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import numpy as np
import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.enabled = False
# =====================
# DATASET (CIFAR-10)
# =====================
transform = transforms.ToTensor()

train_dataset = CIFAR10(root='./data', train=True, download=True, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)

# =====================
# MODEL
# =====================
class CNN_VAE(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.latent_dim = latent_dim

        # Encoder
        self.enc_conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.enc_conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)

        self.fc = nn.Linear(64 * 8 * 8, 128)
        self.fc_mu = nn.Linear(128, latent_dim)
        self.fc_logvar = nn.Linear(128, latent_dim)

        # Decoder
        self.fc_dec = nn.Linear(latent_dim, 128)
        self.fc_up = nn.Linear(128, 64 * 8 * 8)

        self.up = nn.Upsample(scale_factor=2, mode='nearest')
        self.dec_conv1 = nn.Conv2d(64, 32, 3, padding=1)
        self.dec_conv2 = nn.Conv2d(32, 3, 3, padding=1)

    def encode(self, x):
        x = self.pool(F.relu(self.enc_conv1(x)))  # 32x32 -> 16x16
        x = self.pool(F.relu(self.enc_conv2(x)))  # 16x16 -> 8x8
        x = x.view(-1, 64 * 8 * 8)
        x = F.relu(self.fc(x))
        return self.fc_mu(x), self.fc_logvar(x)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        x = F.relu(self.fc_dec(z))
        x = F.relu(self.fc_up(x))
        x = x.view(-1, 64, 8, 8)

        x = F.relu(self.dec_conv1(self.up(x)))   # 8 → 16
        x = torch.sigmoid(self.dec_conv2(self.up(x)))  # 16 → 32

        return x

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

# =====================
# LOSS
# =====================
def loss_function(recon_x, x, mu, logvar):
    BCE = F.binary_cross_entropy(recon_x, x, reduction='sum')
    MSE = F.mse_loss(recon_x, x, reduction='sum')
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return BCE + KLD, BCE, MSE

# =====================
# TRAINING
# =====================
def train(model, epochs=20):
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    model.train()

    losses = []

    for epoch in range(epochs):
        total_loss = 0

        for data, _ in train_loader:
            data = data.to(device)

            optimizer.zero_grad()
            recon, mu, logvar = model(data)

            loss, bce, mse = loss_function(recon, data, mu, logvar)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader.dataset)
        losses.append(avg_loss)

        print(f"Epoch {epoch+1}: Loss={avg_loss:.4f}")

    return losses

# =====================
# CENTROID SAMPLING
# =====================
def compute_centroids(model):
    model.eval()
    class_latents = {i: [] for i in range(10)}

    with torch.no_grad():
        for data, labels in train_loader:
            data = data.to(device)
            mu, _ = model.encode(data)

            for i in range(len(labels)):
                class_latents[labels[i].item()].append(mu[i].cpu())

    stats = {}
    for digit in range(10):
        stacked = torch.stack(class_latents[digit])
        stats[digit] = {
            'mean': stacked.mean(dim=0),
            'std': stacked.std(dim=0)
        }
    return stats

# =====================
# GENERATION COMPARISON
# =====================
def generate_comparison(model, stats):
    model.eval()

    fig, axes = plt.subplots(2, 10, figsize=(15, 4))

    with torch.no_grad():
        for digit in range(10):
            # Random
            z_rand = torch.randn(1, model.latent_dim).to(device)
            img_rand = model.decode(z_rand).cpu().squeeze()

            # Centroid
            mean = stats[digit]['mean'].to(device)
            std = stats[digit]['std'].to(device)
            z_cent = torch.randn(1, model.latent_dim).to(device) * (0.5 * std) + mean
            img_cent = model.decode(z_cent).cpu().squeeze()

            axes[0, digit].imshow(img_rand.permute(1,2,0))
            axes[0, digit].axis('off')

            axes[1, digit].imshow(img_cent.permute(1,2,0))
            axes[1, digit].axis('off')

    plt.suptitle("Top: Random | Bottom: Centroid Sampling")
    plt.show()

# =====================
# LATENT INTERPOLATION
# =====================
def latent_interpolation(model):
    model.eval()

    with torch.no_grad():
        data_iter = iter(train_loader)
        images, _ = next(data_iter)
        images = images[:2].to(device)

        mu, _ = model.encode(images)
        z1, z2 = mu[0], mu[1]

        interpolations = []
        for alpha in torch.linspace(0, 1, 10):
            z = (1 - alpha) * z1 + alpha * z2
            decoded = model.decode(z.unsqueeze(0)).cpu()
            interpolations.append(decoded)

    fig, axes = plt.subplots(1, 10, figsize=(15, 2))
    for i, img in enumerate(interpolations):
        axes[i].imshow(img.squeeze().permute(1,2,0))
        axes[i].axis('off')

    plt.suptitle("Latent Space Interpolation")
    plt.show()


def visualize_latent_space(model):
    model.eval()

    latents = []
    labels_list = []

    with torch.no_grad():
        for data, labels in train_loader:
            data = data.to(device)
            mu, _ = model.encode(data)

            latents.append(mu.cpu())
            labels_list.append(labels)

    latents = torch.cat(latents).numpy()
    labels_list = torch.cat(labels_list).numpy()

    # PCA to 2D
    pca = PCA(n_components=2)
    latents_2d = pca.fit_transform(latents)

    plt.figure(figsize=(8,6))
    scatter = plt.scatter(latents_2d[:,0], latents_2d[:,1],
                          c=labels_list, cmap='tab10', s=5)

    plt.colorbar(scatter)
    plt.title("Latent Space Visualization (PCA)")
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.show()

# =====================
# MAIN
# =====================
latent_dim = 64
model = CNN_VAE(latent_dim).to(device)

losses = train(model)

# Plot loss
plt.plot(losses)
plt.title("Training Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.show()

# Results
stats = compute_centroids(model)
generate_comparison(model, stats)
latent_interpolation(model)
visualize_latent_space(model)