"""
Attention U-Net inference service - loads the trained checkpoint once and
exposes a simple segment_lesion() function for the pipeline.

NOTE: this file loads the checkpoint at import time. Don't import it until
models/checkpoints/attention_unet_best.pth exists (i.e. after Day 2-3 training).
"""

import torch
import yaml

from models.architectures.attention_unet import AttentionUNet

with open("config/config.yaml") as f:
    _cfg = yaml.safe_load(f)

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_model = AttentionUNet().to(_device)
_model.load_state_dict(
    torch.load(f"{_cfg['paths']['checkpoints_dir']}/attention_unet_best.pth", map_location=_device)
)
_model.eval()


def segment_lesion(preprocessed_image):
    """
    Args:
        preprocessed_image: numpy array (256, 256, 3), float32, 0-1 range
    Returns:
        numpy array (256, 256): raw probability mask, values 0-1
    """
    tensor = torch.from_numpy(preprocessed_image).permute(2, 0, 1).unsqueeze(0).float().to(_device)
    with torch.no_grad():
        logits = _model(tensor)
        probs = torch.sigmoid(logits)
    return probs.squeeze().cpu().numpy()
