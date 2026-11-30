"""Run on a login node; no GPU required."""
from pathlib import Path
import shutil
from datasets import load_dataset, load_from_disk
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, AutoConfig

root = Path('assets')
root.mkdir(exist_ok=True)
model = root / 'qwen3-0.6b-base'
snapshot_download('Qwen/Qwen3-0.6B-Base', local_dir=model,
                  allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model', '*.jinja'])
AutoTokenizer.from_pretrained(model, local_files_only=True)
AutoConfig.from_pretrained(model, local_files_only=True)
path = root / 'wikitext-103-raw-v1'
if not path.exists():
    temp = root / 'wikitext-103-raw-v1.tmp'
    if temp.exists():
        shutil.rmtree(temp)
    ds = load_dataset('Salesforce/wikitext', 'wikitext-103-raw-v1')
    ds.save_to_disk(str(temp))
    temp.rename(path)
print(load_from_disk(str(path)))
print('Offline model and dataset prepared.')
