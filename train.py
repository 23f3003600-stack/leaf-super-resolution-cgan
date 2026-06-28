import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms


class LeafDataset(Dataset):
    def __init__(self, lr_dir, hr_dir=None):
        self.lr_dir = lr_dir
        self.hr_dir = hr_dir
        self.files = sorted(os.listdir(lr_dir))

        self.lr_tf = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor()
        ])

        self.hr_tf = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        name = self.files[idx]
        lr = Image.open(os.path.join(self.lr_dir, name)).convert("RGB")
        lr = self.lr_tf(lr)

        if self.hr_dir:
            hr = Image.open(os.path.join(self.hr_dir, name)).convert("RGB")
            hr = self.hr_tf(hr)
            return lr, hr, name

        return lr, name


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),

            nn.Upsample(scale_factor=2, mode='bilinear'),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),

            nn.Upsample(scale_factor=2, mode='bilinear'),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 3, 3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1),
            nn.LeakyReLU(0.2),

            nn.Conv2d(64, 128, 4, 2, 1),
            nn.LeakyReLU(0.2),

            nn.Conv2d(128, 256, 4, 2, 1),
            nn.LeakyReLU(0.2),

            nn.Conv2d(256, 1, 4, 1, 0),
            nn.Sigmoid()
        )

    def forward(self, x):
        out = self.net(x)
        return out.view(x.size(0), -1).mean(dim=1, keepdim=True)


def train(train_lr_path, train_hr_path, epochs=40, batch_size=16, save_path="best_G.pth"):
    train_dataset = LeafDataset(train_lr_path, train_hr_path)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    G = Generator().to(device)
    D = Discriminator().to(device)

    l1 = nn.L1Loss()
    bce = nn.BCELoss()

    opt_G = torch.optim.Adam(G.parameters(), lr=1e-4, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(D.parameters(), lr=1e-4, betas=(0.5, 0.999))

    scheduler_G = torch.optim.lr_scheduler.StepLR(opt_G, step_size=5, gamma=0.5)
    scheduler_D = torch.optim.lr_scheduler.StepLR(opt_D, step_size=5, gamma=0.5)

    best_loss = float("inf")
    patience = 3
    counter = 0

    for epoch in range(epochs):
        G.train()
        D.train()

        total_g_loss = 0
        total_d_loss = 0

        for lr, hr, _ in train_loader:
            lr, hr = lr.to(device), hr.to(device)
            batch_size_actual = lr.size(0)

            real_labels = torch.ones(batch_size_actual, 1).to(device)
            fake_labels = torch.zeros(batch_size_actual, 1).to(device)

            fake_imgs = G(lr)
            real_loss = bce(D(hr), real_labels)
            fake_loss = bce(D(fake_imgs.detach()), fake_labels)
            d_loss = (real_loss + fake_loss) / 2

            opt_D.zero_grad()
            d_loss.backward()
            torch.nn.utils.clip_grad_norm_(D.parameters(), 1.0)
            opt_D.step()

            fake_imgs = G(lr)
            adv_loss = bce(D(fake_imgs), real_labels)
            recon_loss = l1(fake_imgs, hr)
            g_loss = recon_loss + 0.001 * adv_loss

            opt_G.zero_grad()
            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0)
            opt_G.step()

            total_g_loss += g_loss.item()
            total_d_loss += d_loss.item()

        avg_g_loss = total_g_loss / len(train_loader)

        if avg_g_loss < best_loss:
            best_loss = avg_g_loss
            counter = 0
            torch.save(G.state_dict(), save_path)
        else:
            counter += 1

        if counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

        scheduler_G.step()
        scheduler_D.step()

        print(f"Epoch {epoch+1}/{epochs} | G Loss: {avg_g_loss:.4f} | D Loss: {total_d_loss/len(train_loader):.4f}")

    print(f"Training done. Best model saved to {save_path}")


if __name__ == "__main__":
    train_lr_path = "/kaggle/input/competitions/plant-leaves-super-resolution-challenge/train_Low_Resolution"
    train_hr_path = "/kaggle/input/competitions/plant-leaves-super-resolution-challenge/train_High_Resolution"
    train(train_lr_path, train_hr_path)
