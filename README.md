# wm-01 · Bouncing ball: autoencoder vs VAE with a 2D latent

**Part 1 of a series on world models.** Before building world models on a real environment, this repo checks on a toy problem what a learned latent space actually captures, and what the KL term of a VAE changes.

> Series: **wm-01 bouncing ball** → wm-02 Crafter, generative world model (coming soon) → wm-03 Crafter, JEPA (coming soon)

## The question

Each image shows a single ball on a black background. Its position (x, y) is the **only** thing that varies, so the images have exactly two factors of variation, the same size as the latent.

The models only ever see pixels, never the coordinates. So:

1. Does a 2-number latent rediscover the position of the ball on its own?
2. How does the latent of a VAE differ from the latent of a plain autoencoder?
3. What happens when the weight of the KL term (β) changes?

Because the true positions are known, every answer can be checked directly: this is linear probing in miniature.

## Dataset

- 22,000 grayscale images of 32 × 32 pixels (20,000 train / 2,000 validation), fixed seed.
- One ball of radius 4, with its center drawn **uniformly at random as real numbers**, inside bounds that keep the ball fully in the image (4.5 to 26.5).
- **Anti-aliased edge**: pixels are 1 inside the disc, 0 outside, with a linear ramp over one pixel at the edge.

The soft edge matters. With a binary disc, moving the ball by a fraction of a pixel usually changes no pixel at all, so the data would move in steps. With the soft edge, every position gives a unique image that varies continuously, which is what a smooth latent needs.

Sanity checks before training: a mosaic with the true center overlaid, a scatter plot of the positions (uniform over the square), and a histogram of the pixel sum of each image (all within 50.3 to 50.7, i.e. the same ball everywhere, never clipped).

## Models

Both models share exactly the same encoder and decoder (built by the same functions), so the only differences are the latent head and the loss.

| | Shape |
|---|---|
| Input | (1, 32, 32) |
| 4 × [Conv 4×4, stride 2, padding 1, ReLU], channels 32 → 64 → 128 → 256 | (256, 2, 2) |
| Flatten | 1024 |
| **Autoencoder**: Linear → z | 2 |
| **VAE**: two Linear heads → μ and log σ², then z = μ + σ · ε | 2 + 2 |
| Linear → ReLU → Unflatten | (256, 2, 2) |
| 4 × ConvTranspose 4×4, stride 2, padding 1 (ReLU, Sigmoid at the end) | (1, 32, 32) |

**Losses**

- Autoencoder: binary cross-entropy (BCE) between the reconstruction and the input.
- VAE: BCE + β · KL(N(μ, σ²) ‖ N(0, I)), with the closed-form KL `−½ Σ (1 + log σ² − μ² − σ²)`.

Training: Adam, learning rate 1e-3, batch size 64, 20 epochs, seed 42.

### Design choices

- **Padding of 1 with 4×4 kernels and stride 2**: every layer halves the size exactly (32 → 16 → 8 → 4 → 2), so the decoder is a clean mirror of the encoder.
- **Loss reduction**: both terms are **summed** within each image (over the 1,024 pixels and over the latent dimensions), then **averaged over the batch**. Averaging the BCE over pixels would divide the reconstruction term by 1,024 relative to the KL and push the model toward posterior collapse.
- **log σ² instead of σ**: a linear layer can output any real number; the exponential turns it into a valid, strictly positive variance, and small variances stay easy to reach.
- **Visualizations decode μ, not a sampled z**: the sampling noise is useful during training, but at evaluation it only adds randomness to what we want to look at.

## Results

### Training

![VAE training curves](figures/vae_beta1_metrics_graph.png)

The VAE reaches a BCE of about **15.2** with a KL of about **7.7**, with train and validation curves on top of each other.

A BCE of 0 is not reachable here: because of the soft edge, even a perfect prediction of a pixel at 0.4 has a nonzero cross-entropy. The floor, computed on the data itself, is about **12.6** per image. The model is within about 2.6 of it.

### Reconstructions

![VAE reconstructions](figures/vae_reconstructions.png)

To measure where the ball is redrawn, the center of mass of each reconstruction is compared with the true position.

![Autoencoder reconstructions](figures/autoencoder_reconstructions.png)

Measured on the 2,000 validation images:

| Model | Mean position error | Worst image |
|---|---|---|
| VAE (β = 1) | 0.12 px | 0.32 px |
| Autoencoder | 0.19 px | 10.7 px |

On average, both models redraw the ball with **sub-pixel precision** from only two numbers: the two numbers do contain the position. The worst case tells them apart: a few autoencoder reconstructions put the ball more than 10 pixels away, while the VAE never misses by more than a third of a pixel. These are the images that land on the seam of the autoencoder's latent space, described below.

### Latent space: the VAE learns a smooth map of the position

![VAE latent space](figures/vae_latent_space.png)

Each point is the μ of one validation image, colored by the true x (left) and the true y (right). The colors form two smooth gradients along two different directions: without ever seeing the coordinates, the VAE built a continuous, slightly rotated and warped map of the ball position, centered on the origin by the KL term.

![VAE decoded latent grid](figures/vae_latent_manifold.png)

Decoding a regular grid of latent points confirms it: everywhere, one clean ball that moves smoothly from cell to cell. At the edges of the grid, the ball stops moving: the decoder never saw a ball beyond the dataset bounds, so the far regions of the latent are squeezed against the image border.

### Latent space: the autoencoder folds its map

![Autoencoder latent space](figures/autoencoder_latent_space.png)

The autoencoder reconstructs just as well, but its latent is very different:

- it spreads from about −17 to 10, since nothing pulls it toward the origin;
- it is made of **two lobes glued along a seam**: around the seam, points that are neighbors in the latent correspond to balls far apart in the image (see the yellow and purple points touching on the y plot).

![Autoencoder decoded latent grid](figures/autoencoder_latent_manifold.png)

The decoded grid shows the seam as a diagonal band of ghost images: half-visible double balls, faint blobs, tiny dots. On each side of it, the ball jumps from one part of the image to another. The decoder was only ever trained on the points where images landed, and has to improvise in between.

**Why the VAE latent is regular.** The autoencoder maps each image to a single point, and nothing forces those points to be organized: the map can stretch, fold, and leave gaps. The VAE maps each image to a zone, and the KL keeps these zones wide and packed around the origin, so they overlap and the decoder is trained to draw a valid ball everywhere in the occupied space. A fold like the autoencoder's would force overlapping zones to decode into very different images, which the overlap does not allow.

### Effect of β

![β comparison](figures/vae_beta_comparison.png)

Five VAEs trained with the same seed, same initial weights and same data order; only β changes.

| β | BCE | KL dim 1 | KL dim 2 | Mean position error |
|---|---|---|---|---|
| 1 | 15.2 | 3.88 | 3.83 | 0.12 px |
| 5 | ≈ 21 | 2.89 | 2.83 | 0.18 px |
| 15 | ≈ 38 | 2.02 | 1.97 | 0.26 px |
| 30 | ≈ 72 | 1.26 | 1.23 | 0.56 px |
| 100 | 179.2 | 0.00 | 0.00 | 8.48 px |

Four observations:

1. **Less information, more blur.** As β grows, the KL (the amount of information the latent keeps about each image) goes down. The ball stays in the right place, but gets blurrier: with wider zones, the decoder averages over the possible positions. The blur is the model's uncertainty made visible.
2. **No partial collapse.** At every β, both dimensions carry the same amount of information, and they collapse together. My prediction was that one dimension would collapse first around β = 30; it did not. x and y are perfectly symmetric factors (same range, same weight in the reconstruction), so there is no reason to sacrifice one before the other.
3. **The axes align.** At β = 1, the map is rotated by about 45°. From β = 5 on, x varies along one latent axis and y along the other, and the cloud becomes a square: the latent turns into a copy of the square of possible positions. A stronger KL favors solutions where each axis carries one independent factor, which is the β-VAE effect.
4. **Full collapse at β = 100.** The KL drops to zero, and the BCE settles at 179.2, matching the BCE of always predicting the mean image of the dataset (178.8, computed on the data). The decoder draws the same grey blob for every input.

## Takeaways

- A 2D latent trained only on pixels recovers the position of the ball with sub-pixel precision, for both models. **Reconstruction quality alone does not tell the two models apart.**
- The difference is in the **structure** of the latent: continuous for the VAE, folded with a seam for the autoencoder. This is the property that matters for a world model, where a dynamics model has to move through the latent space.
- β trades **precision for regularity**: less information and blurrier reconstructions, but a more ordered latent with axes aligned on the true factors, up to a collapse threshold.
- Small sanity checks paid off: the pixel-sum histogram, the BCE floor, and the mean-image baseline turned curves into numbers that can be interpreted.

## Next steps

- **Dynamics**: generate sequences of a bouncing ball, freeze the encoder, and predict z(t+1). A single z(t) should not be enough, since one frame gives the position but not the velocity.
- **Crafter**: the same pipeline on a real environment (wm-02), then a JEPA on the same data (wm-03), compared with probing on the true game state.

## Reproduce

```bash
uv sync
uv run src/generate_ball_dataset.py   # writes data/train_dataset.npz and data/validation_dataset.npz
uv run src/main.py                    # trains the VAEs (one per β) or the autoencoder, see MODE_VAE and BETAS
uv run src/visualize.py               # reconstructions, latent space and decoded grid for one model (see MODEL_CLASS and RUN_NAME)
uv run src/compare_betas.py           # β comparison figure
```

Run every script from the repository root.