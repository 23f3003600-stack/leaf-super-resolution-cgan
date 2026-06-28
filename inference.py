import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from train import Generator, LeafDataset


def tensor_to_string(t):
    img = t.permute(1, 2, 0).cpu().numpy()
    img = (img * 255).clip(0, 255).astype(np.uint8)
    return " ".join(map(str, img.flatten()))


def run_inference(test_path, model_path="best_G.pth", output_path="submission.csv"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    G = Generator().to(device)
    G.load_state_dict(torch.load(model_path, map_location=device))
    G.eval()

    test_dataset = LeafDataset(test_path, hr_dir=None)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    rows = []
    with torch.no_grad():
        for lr, name in test_loader:
            lr = lr.to(device)
            pred = G(lr)[0]
            pixel_str = tensor_to_string(pred)
            rows.append([name[0], pixel_str])

    df = pd.DataFrame(rows, columns=["Id", "Pixels"])
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} predictions to {output_path}")


if __name__ == "__main__":
    test_path = "/kaggle/input/competitions/plant-leaves-super-resolution-challenge/test_Low_Resolution"
    run_inference(test_path)
