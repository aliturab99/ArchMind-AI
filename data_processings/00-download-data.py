from pathlib import Path
import tarfile
from huggingface_hub import snapshot_download


# ==================== CONFIGURATION ====================
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "raw_cubicasa"

REPO_ID = "Tristan12138/cubicasa5k-skv4"
TAR_FILE = RAW_DIR / "images.tar"
EXTRACT_DIR = RAW_DIR


# ==================== DOWNLOAD DATASET ====================
def download_dataset():
    """Download the CubiCasa5K dataset from Hugging Face."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading CubiCasa5K dataset...")
    snapshot_download(repo_id=REPO_ID,repo_type="dataset",local_dir=str(RAW_DIR))
    print("Dataset download complete!")


# ==================== EXTRACT IMAGES ====================
def extract_images():
    """Extract images.tar into the raw_cubicasa directory."""
    if not TAR_FILE.exists():
        raise FileNotFoundError(f"Archive not found: {TAR_FILE}")
    print("Extracting images.tar...")
    
    with tarfile.open(TAR_FILE, "r") as tar:
        tar.extractall(path=EXTRACT_DIR,filter="data")
    print("Extraction complete!")

def main():
    download_dataset()
    extract_images()
    print("\nCubiCasa5K setup completed successfully!")


if __name__ == "__main__":
    main()
