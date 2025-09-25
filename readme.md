# Report: Training a DCGAN for Anime Face Generation

## Approach

This project implements a Deep Convolutional Generative Adversarial Network (DCGAN) to generate anime-style faces. The approach follows these steps:

### **Data Preparation** :

* Downloaded the Anime Face Dataset (~63,000 images) from Kaggle.
* Organized images into a single directory and created a PyTorch DataLoader with transformations (resize to 64x64, normalize to [-1,1]).

### **Model Architecture** :

* **Generator** : Starts with a latent vector (noise) of size 100 and uses transposed convolutions to upsample to a 64x64x3 image. Includes BatchNorm and ReLU activations, ending with Tanh.
* **Discriminator** : Uses convolutions to downsample the input image to a single scalar output (real/fake probability). Employs LeakyReLU and spectral normalization for training stability.

### **Training** :

* Trained for 25 epochs using Adam optimizers (lr=0.0002, beta1=0.5).
* Binary Cross-Entropy loss for both networks.
* Alternating updates: Discriminator trained on real and fake batches, then Generator to fool the Discriminator.
* Checkpoints saved every epoch; sample images generated every 5 epochs.

### **Evaluation** :

* Generated 2000 fake images from the final checkpoint.
* Computed Fréchet Inception Distance (FID) between real (resized) and fake images. Lower FID indicates better quality.

### **Tools and Environment** :

* PyTorch for models and training.
* Colab/GPU acceleration assumed.
* pytorch-fid for evaluation.

## Challenges Faced

* **Dataset Handling** : Downloading via Kaggle required API token upload in Colab, which is interactive and error-prone. An alternative using kagglehub was provided but not always reliable.
* **Training Stability** : GANs are notoriously unstable. Spectral normalization in the Discriminator helped, but hyperparameters (e.g., learning rate) needed tuning to avoid mode collapse.
* **Resource Constraints** : Training on 63k images for 25 epochs requires GPU; CPU would be too slow. Memory issues could arise with larger batch sizes.
* **Image Quality** : Early epochs produced noisy outputs; improvements visible by epoch 25, but FID might still be high if training is insufficient.
* **FID Computation** : Ensuring real and fake images are in the same format (64x64 PNG) was crucial; mismatched sizes cause errors.
* **Overfitting/Underfitting** : Monitoring via fixed-noise samples helped track progress, but balancing Generator/Discriminator strength was tricky.

## Results

* **Training Completion** : The model trained successfully for 25 epochs, producing checkpoints and sample grids.
* **Generated Images** : By epoch 25, images show recognizable anime faces with varied features (hair, eyes), though some artifacts remain (e.g., blurriness or distortions).
* **FID Score** : The computed FID was approximately 70.08 (from the notebook output). This indicates moderate quality—ideal FID for GANs is <50, but for 25 epochs on this dataset, it's reasonable. Further training (e.g., 100 epochs) could lower it to ~30-40.
* **Visual Inspection** : Samples improve over epochs: Epoch 5 shows abstract noise; Epoch 25 shows coherent faces. Diversity is present but limited.

Overall, the DCGAN successfully generates anime faces, demonstrating the effectiveness of convolutional architectures for image synthesis. Future improvements could include WGAN-GP for better stability or larger datasets.

### Visualizations of Generated Images

Below are example visualizations from the training process.

![1758785661796](https://file+.vscode-resource.vscode-cdn.net/d%3A/projects/anime%20project/image/readme/1758785661796.png)![1758785517852](https://file+.vscode-resource.vscode-cdn.net/d%3A/projects/anime%20project/image/readme/1758785517852.png)![1758785584491](https://file+.vscode-resource.vscode-cdn.net/d%3A/projects/anime%20project/image/readme/1758785584491.png)![1758785831098](https://file+.vscode-resource.vscode-cdn.net/d%3A/projects/anime%20project/image/readme/1758785831098.png)![1758785961490](https://file+.vscode-resource.vscode-cdn.net/d%3A/projects/anime%20project/image/readme/1758785961490.png)![1758785997258](https://file+.vscode-resource.vscode-cdn.net/d%3A/projects/anime%20project/image/readme/1758785997258.png)![1758786320367](image/readme/1758786320367.png)

### Sample Grid from Epoch 25

* A 8x8 grid of generated images using fixed noise.
* Description: Faces vary in hair color/style, eye shape, and expressions. Some are high-quality, others have minor artifacts like uneven coloring.

  ![1758785338421](image/readme/1758785338421.png)

### Comparison: Real vs. Generated

* Real: Clean, diverse anime faces from dataset.

  ![1758785397730](image/readme/1758785397730.png)![1758785406886](image/readme/1758785406886.png)![1758785414550](image/readme/1758785414550.png)![1758785421874](image/readme/1758785421874.png)![1758785433720](image/readme/1758785433720.png)
* Generated: Similar style but with GAN-specific noise.

  ![1758785661796](image/readme/1758785661796.png)![1758785517852](image/readme/1758785517852.png)![1758785572107](image/readme/1758785572107.png)![1758785584491](image/readme/1758785584491.png)![1758785831098](image/readme/1758785831098.png)![1758785961490](image/readme/1758785961490.png)![1758785997258](image/readme/1758785997258.png)![1758786320367](image/readme/1758786320367.png)

### Progression Over Epochs

* Plot grids from epochs 5, 10, 15, 20, 25 to show improvement.

![1758786088514](image/readme/1758786088514.png)![1758786122983](image/readme/1758786122983.png)![1758786133993](image/readme/1758786133993.png)![1758786145575](image/readme/1758786145575.png)![1758786158894](image/readme/1758786158894.png)
