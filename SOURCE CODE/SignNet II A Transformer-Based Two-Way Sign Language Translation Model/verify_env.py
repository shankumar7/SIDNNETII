import sys

def verify_imports():
    packages = ['numpy', 'pandas', 'keras', 'tensorflow', 'h5py', 'cv2', 'sklearn', 'matplotlib', 'mediapipe', 'nltk']
    success = True
    
    print(f"Python version: {sys.version}")
    print("--- Verifying package imports ---")
    
    for pkg in packages:
        try:
            __import__(pkg)
            print(f"✅ {pkg} imported successfully.")
        except ImportError as e:
            print(f"❌ Failed to import {pkg}: {e}")
            success = False
            
    if success:
        print("\nAll dependencies verified! Environment is ready.")
    else:
        print("\nSome dependencies failed to load.")

if __name__ == "__main__":
    verify_imports()
