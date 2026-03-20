# src/datasets/dataset.py
# Load NEU-DET và chia thành các task cho Class-Incemental Learning

from asyncio import tasks
import os
import sys
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# Import config từ folder configs/
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "configs"))
import config



# ==================== TRANSFORMS ====================

def get_transforms():
    """Trả về các transform cho train và val."""
    
    train_transform = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], # ImageNet stats
                             std=[0.229, 0.224, 0.225]), 
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    
    return train_transform, val_transform


# ==================== DATASET CLASS ====================

class NEUDataset(Dataset):
    """
    Dataset cho NEU-DET.
    
    Cấu trúc thư mục yêu cầu:
        datasets/NEU-DET/
            train/
                image/
                    crazing/ *.jpg
                    inclusion/ *.jpg
                    patches/ *.jpg
                    pitted_surface/ *.jpg
                    rolled-in_scale/ *.jpg
                    scratches/ *.jpg
            validation/
                image/
                    crazing/ *.jpg
                    inclusion/ *.jpg
                    patches/ *.jpg
                    pitted_surface/ *.jpg
                    rolled-in_scale/ *.jpg
                    scratches/ *.jpg    
    """
    
    def __init__(self, root, split, class_ids, transform=None):
        """
        Args:
            root: đường dẫn đến NEU-DET (config.DATA_ROOT)
            split: "train" hoặc "validation"
            class_ids: list các class id thuộc task hiện tại, ví dụ [0, 1] cho Task 1
            transform: các transform áp dụng lên ảnh
        """
        self.transform = transform
        self.samples = [] # list of (image_path, label) tuples
        
        split_dir = os.path.join(root, split, "images")
        
        for class_id in class_ids:
            class_name = config.CLASS_NAMES[class_id]
            class_dir = os.path.join(split_dir, class_name)
            
            for fname in os.listdir(class_dir):
                if fname.lower().endswith(('.jpg', '.png', '.bmp')):
                    img_path = os.path.join(class_dir, fname)
                    self.samples.append((img_path, class_id))
                    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        
        if self.transform:
            image = self.transform(image)
            
        return image, label
    
    
# ==================== SPLIT INTO TASKS ====================
    
def split_into_tasks(root=None):
    """
    Chia NEU-DET thành các task dựa theo config.TASK_SPLIT.
        
    Returns:
        tasks: list of dict, mỗi dict chứa 'train_dataset' và 'val_dataset' cho task đó, mỗi phần tử là:
            {
                "train_id": int
                "class_ids": list[int],
                "train_loader": DataLoader,
                "val_loader": DataLoader,
            }
    """
    if root is None:
        root = config.DATA_ROOT
            
    train_transform, val_transform = get_transforms()
    tasks = []
        
    for task_id, class_ids in enumerate(config.TASK_SPLIT):
        train_dataset = NEUDataset(root, "train", class_ids, train_transform)
        val_dataset = NEUDataset(root, "validation", class_ids, val_transform)
            
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.BATCH_SIZE,
            shuffle=True,
            num_workers=config.NUM_WORKERS,
            pin_memory=True,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.BATCH_SIZE,
            shuffle=False,
            num_workers=config.NUM_WORKERS,
            pin_memory=True,
        )
            
        tasks.append({
            "task_id": task_id,
            "class_ids":class_ids,
            "train_loader": train_loader,
            "val_loader": val_loader,
        })
            
        print(f"Task {task_id + 1} "
                f"classes={[config.CLASS_NAMES[i] for i in class_ids]} "
                f"| train={len(train_dataset)} | val={len(val_dataset)}")
        
    return tasks
    

# ==================== QUICK TEST ====================

if __name__ == "__main__":
    tasks = split_into_tasks()
    
    # Kiểm tra batch batch đầu tiên của task 1
    image, labels = next(iter(tasks[0]["train_loader"]))
    print(f"\nBatch shape : {image.shape}") #[32, 3, 224, 224]
    print(f"Labels : {labels}")