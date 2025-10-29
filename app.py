"""
Streamlit Text-to-Image Generator (Android-friendly)

- Default backend: Hugging Face Inference API (recommended for Android).
  Set environment variable HUGGINGFACE_API_TOKEN to your HF token.
- Optional fallback: Local generation with diffusers (requires heavy downloads,
  GPU or a capable CPU, probably impractical on most phones).

Run:
    streamlit run app.py

Notes for Android (Termux/Pydroid):
- Install Python and pip.
- Install requirements: pip install -r requirements.txt
- Export your HF token:
    export HUGGINGFACE_API_TOKEN="hf_xxx"
- Then run the streamlit command above.

Author: ChatGPT (helper)
"""

import os
import io
import base64
import time
import json
import requests
from PIL import Image
import streamlit as st

# Optional local imports (only used if user selects Local backend)
try:
    import torch
    from diffusers import StableDiffusionPipeline
except Exception:
    torch = None
    StableDiffusionPipeline = None

st.set_page_config(page_title="Text→Image (Android)", layout="centered")

st.title("📸 Text → Image Generator (Android-friendly)")

# Sidebar: backend & keys
st.sidebar.header("Backend & Settings")
backend = st.sidebar.selectbox("Backend", ["Hugging Face (recommended)", "Local (diffusers, heavy)"])

if backend == "Hugging Face (recommended)":
    hf_token = st.sidebar.text_input("Hugging Face API token", value=os.getenv("HUGGINGFACE_API_TOKEN", ""), type="password")
    hf_model = st.sidebar.text_input("HF model (repo)", value="stabilityai/stable-diffusion-2-1", help="Common choices: stabilityai/stable-diffusion-2-1 or runwayml/stable-diffusion-v1-5")
    st.sidebar.markdown("Set `HUGGINGFACE_API_TOKEN` as environment variable or paste token above.")
else:
    st.sidebar.info("Local backend requires heavy model downloads and a capable device.")
    local_model = st.sidebar.text_input("Local model repo id", value="runwayml/stable-diffusion-v1-5")
    use_cuda = st.sidebar.checkbox("Use GPU / CUDA if available", value=False)

# Generate controls
st.markdown("### Prompt")
prompt = st.text_area("Enter text prompt", height=130, placeholder="A fantasy castle on a cliff at sunset, cinematic, ultra-detailed")

col1, col2 = st.columns(2)
with col1:
    steps = st.slider("Steps", 1, 100, 28)
    height = st.selectbox("Height", [512, 640, 768], index=0)
with col2:
    width = st.selectbox("Width", [512, 640, 768], index=0)
    guidance = st.slider("CFG / Guidance scale", 1.0, 30.0, 7.5)

seed = st.number_input("Seed (0 = random)", min_value=0, max_value=2**31 - 1, value=0, step=1)

generate_btn = st.button("🪄 Generate Image")

def show_image_and_download(pil_img: Image.Image, filename="generated.png"):
    st.image(pil_img, use_column_width=True)
    buffered = io.BytesIO()
    pil_img.save(buffered, format="PNG")
    b64 = base64.b64encode(buffered.getvalue()).decode()
    href = f'<a href="data:file/png;base64,{b64}" download="{filename}">⬇️ Download image</a>'
    st.markdown(href, unsafe_allow_html=True)

def call_huggingface_inference(prompt: str, model_repo: str, token: str, width:int=512, height:int=512, steps:int=28, guidance:float=7.5, seed:int=0):
    """
    Calls HuggingFace Inference API for text-to-image.
    Returns PIL.Image on success, raises on error.
    """
    if not token:
        raise Exception("Hugging Face API token is required for this backend.")
    url = f"https://api-inference.huggingface.co/models/{model_repo}"
    headers = {"Authorization": f"Bearer {token}"}

    # The HF Inference API accepts various payloads depending on model.
    payload = {
        "inputs": prompt,
        "options": {"wait_for_model": True},
        "parameters": {
            "width": width,
            "height": height,
            "num_inference_steps": steps,
            "guidance_scale": guidance,
        }
    }
    if seed and seed != 0:
        payload["parameters"]["seed"] = int(seed)

    # Send request (binary image can come back)
    response = requests.post(url, headers=headers, json=payload, stream=True, timeout=300)
    # Some HF models stream back images as raw bytes; others return JSON with base64
    content_type = response.headers.get("content-type", "")
    if response.status_code != 200:
        # try to show json
        try:
            err = response.json()
        except Exception:
            err = response.text
        raise Exception(f"HuggingFace API error {response.status_code}: {err}")

    if "image" in content_type or response.content[:4] == b"\x89PNG":
        # raw image bytes
        return Image.open(io.BytesIO(response.content)).convert("RGB")
    else:
        # attempt to parse json that may contain base64
        data = response.json()
        # data may be a dict or a list. Try to find an image.
        # Common HF response: [{"generated_image": "<base64>"}] or {"image": "data:image/png;base64,...."}
        def extract_image_from_json(obj):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if isinstance(v, str) and v.startswith("data:image"):
                        # data URL
                        b64 = v.split(",", 1)[1]
                        return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
                    if isinstance(v, str):
                        try:
                            # maybe raw base64
                            img = Image.open(io.BytesIO(base64.b64decode(v)))
                            return img.convert("RGB")
                        except Exception:
                            continue
                    elif isinstance(v, (list, dict)):
                        result = extract_image_from_json(v)
                        if result:
                            return result
            elif isinstance(obj, list):
                for item in obj:
                    result = extract_image_from_json(item)
                    if result:
                        return result
            return None

        img = extract_image_from_json(data)
        if img:
            return img
        else:
            raise Exception("No image found in HuggingFace response — response data: " + json.dumps(data)[:1000])

def run_local_diffusers(prompt: str, model_repo: str, width:int, height:int, steps:int, guidance:float, seed:int, use_cuda:bool):
    if StableDiffusionPipeline is None:
        raise Exception("diffusers or torch not installed. See requirements and enable Local backend only if you installed them.")
    device = "cuda" if torch and torch.cuda.is_available() and use_cuda else "cpu"
    # instantiate pipeline
    st.info("Loading model (this can take a while on first run)...")
    pipe = StableDiffusionPipeline.from_pretrained(model_repo, torch_dtype=torch.float16 if device=="cuda" else torch.float32)
    pipe = pipe.to(device)
    generator = None
    if seed and seed != 0:
        generator = torch.Generator(device=device).manual_seed(int(seed))
    result = pipe(prompt, height=height, width=width, num_inference_steps=steps, guidance_scale=guidance, generator=generator)
    img = result.images[0]
    return img

# Handle generation
if generate_btn:
    if not prompt or prompt.strip() == "":
        st.error("Please enter a prompt.")
    else:
        with st.spinner("Generating image..."):
            try:
                if backend.startswith("Hugging Face"):
                    img = call_huggingface_inference(prompt=prompt, model_repo=hf_model, token=hf_token, width=width, height=height, steps=steps, guidance=guidance, seed=seed)
                    show_image_and_download(img, filename="t2i_hf.png")
                else:
                    img = run_local_diffusers(prompt=prompt, model_repo=local_model, width=width, height=height, steps=steps, guidance=guidance, seed=seed, use_cuda=use_cuda)
                    show_image_and_download(img, filename="t2i_local.png")
            except Exception as e:
                st.error(f"Generation failed: {e}")
                st.exception(e)

# Examples & help
st.markdown("---")
st.markdown("**Tips**: Short prompts work, but adding style tokens helps: `photorealistic`, `cinematic`, `hyper-detailed`, `8k`, `award winning`.")
st.markdown("**Privacy**: Your prompts are sent to the backend you choose (Hugging Face or locally). Don't send private secrets in prompts.")
st.markdown("**Android notes**: Use the Hugging Face backend for the smoothest Android experience. Local backend requires large downloads and likely won't run on standard phones.")
st.markdown("---")
st.markdown("Need help getting API tokens or making this run on your phone? Tell me your Android environment (Termux or Pydroid) and I can give step-by-step commands.")
