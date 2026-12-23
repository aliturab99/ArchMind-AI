from huggingface_hub import snapshot_download
import tarfile

snapshot_download(
    repo_id="Tristan12138/cubicasa5k-skv4",
    repo_type="dataset",
    local_dir="../raw_cubicasa"
)


with tarfile.open("../raw_cubicasa/images.tar", "r") as tar:
    tar.extractall(path="../raw_cubicasa/")

print("Extraction complete!")
