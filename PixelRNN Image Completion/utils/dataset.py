from pathlib import Path
from typing import List, Tuple
from PIL import Image
import numpy as np
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

def _find_candidate_dirs(root: str):
    """
    Find occluded and original image directories based on the specific dataset structure:
    - train/occluded_images/ (contains occluded_bed_1.jpg, occluded_bed_2.jpg, ...)
    - train/original_images/ (contains bed_1.jpg, bed_2.jpg, ...)
    """
    root_p = Path(root)
    
    # First check if we're in the train folder
    train_dir = root_p / "train"
    if train_dir.exists():
        occluded_dir = train_dir / "occluded_images"
        original_dir = train_dir / "original_images"
        if occluded_dir.exists() and original_dir.exists():
            return occluded_dir, original_dir
    
    # Fallback: look for common patterns
    names = [d.name.lower() for d in root_p.iterdir() if d.is_dir()]
    occl_candidates = [n for n in names if 'occluded' in n or 'mask' in n or 'occl' in n]
    orig_candidates = [n for n in names if 'original' in n or 'gt' in n or 'target' in n or 'unoccluded' in n or 'clean' in n]

    occluded_dir = None
    original_dir = None
    if occl_candidates:
        occluded_dir = root_p / occl_candidates[0]
    if orig_candidates:
        original_dir = root_p / orig_candidates[0]

    if occluded_dir is None or original_dir is None:
        for d in root_p.iterdir():
            if not d.is_dir():
                continue
            subnames = [s.name.lower() for s in d.iterdir() if s.is_dir()]
            occl_sub = [n for n in subnames if 'occluded' in n or 'mask' in n or 'occl' in n]
            orig_sub = [n for n in subnames if 'original' in n or 'gt' in n or 'target' in n or 'unoccluded' in n or 'clean' in n]
            if occl_sub and orig_sub:
                occluded_dir = d / occl_sub[0]
                original_dir = d / orig_sub[0]
                break

    if occluded_dir is None or original_dir is None:
        occluded_dir = root_p
        original_dir = root_p

    return occluded_dir, original_dir

def _to_rgb(img: Image.Image) -> Image.Image:
    return img.convert("RGB") if img.mode != "RGB" else img

def _match_pairs(occl_dir: Path, orig_dir: Path) -> List[Tuple[Path, Path]]:
    """
    Match occluded and original images based on naming pattern:
    - occluded_bed_1.jpg -> bed_1.jpg
    - occluded_bed_2.jpg -> bed_2.jpg
    etc.
    """
    # Get all image files
    occl_files = {p.stem.lower(): p for p in occl_dir.rglob("*") if p.suffix.lower() in [".png", ".jpg", ".jpeg"]}
    orig_files = {p.stem.lower(): p for p in orig_dir.rglob("*") if p.suffix.lower() in [".png", ".jpg", ".jpeg"]}
    
    pairs = []
    for occl_stem, occl_path in occl_files.items():
        # Extract the base name by removing 'occluded_' prefix
        if occl_stem.startswith('occluded_'):
            base_name = occl_stem[9:]  # Remove 'occluded_' prefix
            if base_name in orig_files:
                pairs.append((occl_path, orig_files[base_name]))
            else:
                print(f"Warning: No matching original for {occl_stem}")
        else:
            print(f"Warning: Occluded file doesn't follow naming pattern: {occl_stem}")
    
    print(f"Found {len(pairs)} matching pairs")
    return pairs

class ImageCompletionDataset(Dataset):
    def __init__(self, dataset_root: str, image_size: int = 64, train: bool = True):
        self.dataset_root = dataset_root
        self.image_size = image_size
        occl_dir, orig_dir = _find_candidate_dirs(dataset_root)
        print(f"Using occluded dir: {occl_dir}")
        print(f"Using original dir: {orig_dir}")
        
        self.pairs = _match_pairs(occl_dir, orig_dir)

        # Split into train/val
        rng = np.random.RandomState(42)
        rng.shuffle(self.pairs)
        n = len(self.pairs)
        split = int(0.9 * n)
        self.pairs = self.pairs[:split] if train else self.pairs[split:]
        
        print(f"Dataset split: {'train' if train else 'val'} with {len(self.pairs)} images")

        # Augmentations
        aug_list = [A.Resize(image_size, image_size)]
        if train:
            aug_list = [
                A.Resize(image_size, image_size),
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(p=0.25),
                A.ColorJitter(p=0.25),
            ]
        self.aug = A.Compose(aug_list + [A.Normalize(), ToTensorV2()])

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        occl_path, orig_path = self.pairs[idx]
        occl = _to_rgb(Image.open(occl_path))
        orig = _to_rgb(Image.open(orig_path))
        occl = np.array(occl)
        orig = np.array(orig)
        data = self.aug(image=occl); occl_t = data["image"]
        data2 = self.aug(image=orig); orig_t = data2["image"]
        return occl_t, orig_t
