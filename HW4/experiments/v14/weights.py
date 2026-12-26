"""Download only the same official Coder weights used by V10. No additional data."""
from huggingface_hub import snapshot_download
def coder(local=False):
    return snapshot_download("Qwen/Qwen2.5-Coder-7B-Instruct",revision="c03e6d358207e414f1eca0bb1891e29f1db0e242",allow_patterns=["*.safetensors","*.json","*.txt","*.jinja"],local_files_only=local,max_workers=3)
if __name__=="__main__":print(coder())
