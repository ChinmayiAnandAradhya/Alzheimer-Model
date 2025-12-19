import numpy as np
import nibabel as nib
import torch
import io
import base64
import matplotlib.pyplot as plt

def load_nifti(path: str) -> np.ndarray:
    img = nib.load(path)
    arr = img.get_fdata()
    return arr.astype(np.float32)

def to_torch_tensor(volume: np.ndarray, device="cpu") -> torch.Tensor:
    t = torch.tensor(volume, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    return t.to(device)

def fig_to_base64_png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")

def generate_overlay_from_heatmap(input_slice, heat_slice, cmap="hot"):
    def norm(x):
        x = x - x.min()
        if x.max() != 0:
            x = x / x.max()
        return x
    fig, ax = plt.subplots()
    ax.imshow(norm(input_slice), cmap="gray")
    ax.imshow(norm(heat_slice), cmap=cmap, alpha=0.5)
    ax.axis("off")
    return fig_to_base64_png(fig)
