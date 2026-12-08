import os
import shutil
from pathlib import Path

def preprocess_validation():
    """
    Standard preprocessing for Tiny ImageNet validation set:
    1. Reads val_annotations.txt
    2. Creates class directories
    3. Moves images to their class directories
    """
    data_dir = Path(os.environ.get("RESNET_TURNPIKE_DATA_DIR") or "./data")
    val_dir = data_dir / "tiny-imagenet" / "tiny-imagenet-200" / "val"
    img_dir = val_dir / "images"
    
    # Read validation annotations
    with open(val_dir / "val_annotations.txt", "r") as f:
        val_annot = [line.strip().split("\t")[:2] for line in f]
    
    # Create class directories and move images
    for filename, classname in val_annot:
        # Create class folder
        class_dir = val_dir / classname
        class_dir.mkdir(exist_ok=True)
        
        # Move image to class folder
        src = img_dir / filename
        dst = class_dir / filename
        if src.exists():
            shutil.move(str(src), str(dst))
    
    # Clean up
    if img_dir.exists():
        shutil.rmtree(str(img_dir))
    
    print("Validation folder preprocessing complete!")

if __name__ == "__main__":
    preprocess_validation()