# Leaf Super Resolution — cGAN

4x super-resolution on crop leaf images using a conditional GAN trained from scratch. Takes degraded 32x32 inputs and reconstructs 128x128 high-resolution versions. Built for the IIT Madras Plant Leaves Super Resolution Kaggle competition.

The competition had strict constraints — no pretrained weights, no internet access during inference. Everything had to be built and trained from the ground up.

## The problem

Drones and mobile sensors deployed in agricultural fields transmit images that get heavily degraded by compression and sensor noise. A 128x128 leaf image compressed down to 32x32 loses most of the texture information that matters for disease detection — veins, chlorosis patches, necrotic lesions. The goal is to recover that information.

## Architecture

**Generator** — three conv blocks with two 2x bilinear upsampling stages (32→64→128). ReLU activations, Sigmoid output to keep pixels in [0, 1].

**Discriminator** — four strided conv layers with LeakyReLU, outputs a per-image realness score averaged across spatial positions.

**Loss** — combined L1 reconstruction loss + adversarial BCE loss weighted at 0.001. The low adversarial weight keeps training stable while still pushing the generator toward realistic textures.

**Training details:**
- Adam optimizer for both networks, lr=1e-4, betas=(0.5, 0.999)
- StepLR scheduler: lr halved every 5 epochs
- Gradient clipping at 1.0 for both G and D
- Early stopping with patience=3 on generator loss
- Best generator checkpoint saved automatically
- Up to 40 epochs, batch size 16

## Project structure

```
leaf-super-resolution-cgan/
├── train.py          # dataset, model definitions, training loop
├── inference.py      # loads best_G.pth, generates submission CSV
├── requirements.txt
└── README.md
```

## Running locally

```bash
pip install -r requirements.txt

# Train
python train.py

# Generate submission
python inference.py
```

Update the paths inside `train.py` and `inference.py` to point to your local data directories. On Kaggle, the paths are already set to the competition input directory.

## Data format

Input: 32x32 RGB PNGs (low-resolution, degraded)  
Output: 128x128 RGB PNGs (reconstructed high-resolution)  
Submission: CSV with filename and 49,152 space-separated pixel integers per image (128×128×3 flattened)

## Competition

IIT Madras — Plant Leaves Super Resolution Challenge  
Metric: Mean Absolute Error (pixel-level, lower is better)  
Constraints: randomly initialized weights only, no internet during inference
