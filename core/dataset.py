import os
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image


SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


class LoRADataset(Dataset):
    def __init__(self, data_dir, resolution=512, tokenizer=None, augment=True):
        self.data_dir = data_dir
        self.resolution = resolution
        self.tokenizer = tokenizer
        self.items = []
        self.augment = augment

        self.base_transform = transforms.Compose([
            transforms.Resize((resolution, resolution), interpolation=transforms.InterpolationMode.LANCZOS),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

        if augment:
            self.aug_transform = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
                transforms.RandomAffine(degrees=5, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            ])
        else:
            self.aug_transform = None

        self._scan_directory()

    def _scan_directory(self):
        for f in sorted(os.listdir(self.data_dir)):
            ext = os.path.splitext(f)[1].lower()
            if ext not in SUPPORTED_EXTENSIONS:
                continue

            img_path = os.path.join(self.data_dir, f)
            caption_path = os.path.join(self.data_dir, os.path.splitext(f)[0] + ".txt")

            caption = ""
            if os.path.exists(caption_path):
                with open(caption_path, "r", encoding="utf-8") as fh:
                    caption = fh.read().strip()

            self.items.append({"image_path": img_path, "caption": caption})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        image = Image.open(item["image_path"]).convert("RGB")
        image = self.base_transform(image)
        if self.aug_transform is not None:
            image = self.aug_transform(image)
        return {"image": image, "caption": item["caption"]}

    def get_stats(self):
        total = len(self.items)
        captioned = sum(1 for i in self.items if i["caption"])
        return total, captioned


def validate_dataset(data_dir):
    if not os.path.isdir(data_dir):
        return False, "Folder does not exist.", []

    images = []
    for f in os.listdir(data_dir):
        if os.path.splitext(f)[1].lower() in SUPPORTED_EXTENSIONS:
            images.append(f)

    if not images:
        return False, "No images found.", []

    captioned = []
    uncaptioned = []
    for img in images:
        txt = os.path.splitext(img)[0] + ".txt"
        if os.path.exists(os.path.join(data_dir, txt)):
            captioned.append(img)
        else:
            uncaptioned.append(img)

    msg = f"Found {len(images)} images. {len(captioned)} have captions, {len(uncaptioned)} do not."
    if uncaptioned and not captioned:
        msg += "\nWarning: No captions found. The LoRA may not learn what you want."

    return True, msg, images
