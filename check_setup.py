"""
Script kiểm tra setup cho project
"""

import sys

def main():
    print("=" * 50)
    print("CHECK SETUP: Continual Learning Visual Inspection")
    print("=" * 50)
    
    # 1. Python
    print(f"\n[1] Python: {sys.version}")
    
    # 2. PyTorch
    try:
        import torch
        print(f"[2] PyTorch: {torch.__version__}")
        print(f"    CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"    GPU: {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("[2] PyTorch: NOT INSTALLED")
    
    # 3. Avalanche
    try:
        import avalanche
        print(f"[3] Avalanche: {avalanche.__version__}")
    except ImportError:
        print("[3] Avalanche: NOT INSTALLED")
    
    # 4. Other packages
    packages = ['wandb', 'cv2', 'timm', 'sklearn', 'matplotlib']
    print("[4] Other packages:")  
    for pkg in packages:
        try:
            module = __import__(pkg)
            version = getattr(module, '__version__', 'OK')
            print(f"    {pkg}: {version}")
        except ImportError:
            print(f"    {pkg}: NOT INSTALLED")
    
    print("\n" + "=" * 50)
    print("Setup completed!")
    print("=" * 50)

if __name__ == "__main__":
    main()