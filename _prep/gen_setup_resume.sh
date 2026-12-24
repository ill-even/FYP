set -e
cd /c/Users/DC/Desktop/Projects/FYP
PY=.venv_gen/Scripts/python.exe
$PY -m pip install diffusers transformers accelerate safetensors huggingface_hub opencv-python
$PY - <<'P'
from huggingface_hub import snapshot_download
p = snapshot_download('sd2-community/stable-diffusion-2-inpainting', local_dir='data/models/sd2_inpainting',
    allow_patterns=['*.json','*.txt','tokenizer/*','*fp16.safetensors'])
print('MODEL OK', p)
P
$PY - <<'P'
import torch, diffusers
print('diffusers', diffusers.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))
P
echo SETUP DONE
