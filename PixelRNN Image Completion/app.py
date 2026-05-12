import os
from pathlib import Path
import torch
from PIL import Image
import numpy as np
import streamlit as st

from models.pixelrnn import PixelRNN


@st.cache_resource
def load_model(weights_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PixelRNN(in_channels=3, base_channels=64, num_rows=3).to(device)
    ckpt = torch.load(weights_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, device


def preprocess(img: Image.Image, image_size: int = 64):
    img = img.convert("RGB").resize((image_size, image_size))
    x = np.asarray(img).astype(np.float32) / 255.0
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0)  # (1,3,H,W)
    return x


def postprocess(x: torch.Tensor):
    x = x.clamp(0, 1).squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
    x = (x * 255.0).astype(np.uint8)
    return Image.fromarray(x)


def main():
    st.set_page_config(page_title="PixelRNN Image Completion", layout="wide")
    st.title("PixelRNN Image Completion")
    st.markdown("Upload an occluded image; the model reconstructs the missing parts. Optionally upload the original to compare.")

    default_ckpt = str(Path("checkpoints/best.pt").absolute())
    weights_path = st.text_input("Model checkpoint path", value=default_ckpt)
    image_size = st.slider("Inference image size", min_value=32, max_value=256, value=64, step=32)

    occluded_file = st.file_uploader("Upload Occluded Image", type=["png", "jpg", "jpeg"])
    original_file = st.file_uploader("Upload Original Image (optional)", type=["png", "jpg", "jpeg"])

    if not Path(weights_path).exists():
        st.warning("Checkpoint not found. Provide a valid path to best.pt")
        return

    model, device = load_model(weights_path)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("Occluded")
    with col2:
        st.subheader("Reconstructed")
    with col3:
        st.subheader("Original (optional)")

    if occluded_file is not None:
        occl_img = Image.open(occluded_file)
        x = preprocess(occl_img, image_size=image_size).to(device)
        with torch.no_grad():
            pred = model(x)
        recon = postprocess(pred)

        with col1:
            st.image(occl_img, use_column_width=True)
        with col2:
            st.image(recon, use_column_width=True)
        with col3:
            if original_file is not None:
                orig_img = Image.open(original_file)
                st.image(orig_img, use_column_width=True)
            else:
                st.info("Upload the original to compare.")


if __name__ == "__main__":
    main()


