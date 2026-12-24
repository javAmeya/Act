"""Image preprocessing that the repo does in its policy wrapper."""
from torchvision import transforms

# expects float images in [0, 1], shape (B, num_cam, 3, H, W)
normalize_image = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                       std=[0.229, 0.224, 0.225])