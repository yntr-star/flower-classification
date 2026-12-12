# flower-classification

Flower image classification in Python using multimodal feature extraction (HSV color histogram, GLCM texture, and log-transformed Hu moments) with a Nearest Neighbor classifier (`np.linalg.norm`).

## Features Extracted (523 Dimensions)
- **Color (512 features):** 3D HSV color histogram (`8 x 8 x 8` bins) normalized per image via OpenCV.
- **Texture (4 features):** Gray-Level Co-occurrence Matrix (GLCM) properties (`contrast`, `homogeneity`, `energy`, `correlation`) at `distance=1`, `angle=0` using `scikit-image`.
- **Shape (7 features):** Seven Hu moments computed from image moments and log-transformed (`-sign * log10(|hu|)`) to handle scale variation.

## Dataset Structure Expected by `flower.py`
```text
flower-datasets/
├── flower1/
├── flower2/
├── flower3/
├── flower4/
└── test_image.jpg
