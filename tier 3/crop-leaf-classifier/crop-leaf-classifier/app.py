"""Gradio demo: upload a leaf photo, get class probabilities and a top diagnosis."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import gradio as gr
import torch
from PIL import Image, ImageOps

from src.train_cnn import build_transform, load_checkpoint

LOW_CONFIDENCE = 0.6


def checkpoint_path() -> Path:
    """Model file, overridable with the MODEL_PATH environment variable."""
    return Path(os.environ.get("MODEL_PATH", "models/efficientnet_b0.pt"))


@lru_cache(maxsize=1)
def get_model(path: str) -> tuple[torch.nn.Module, dict]:
    """Load the checkpoint once and reuse it."""
    return load_checkpoint(path)


def pretty(name: str) -> str:
    """Turn a PlantVillage folder name into readable text."""
    return name.replace("___", ": ").replace("_", " ")


def diagnose(image: Image.Image | None) -> tuple[dict[str, float], str]:
    """Classify one image and describe the top result."""
    if image is None:
        return {}, "Upload a leaf image to get a prediction."
    path = checkpoint_path()
    if not path.exists():
        return {}, f"No model found at `{path}`. Train one first (see the README)."
    model, checkpoint = get_model(str(path))
    tensor = build_transform()(ImageOps.exif_transpose(image).convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        probabilities = model(tensor).softmax(dim=1)[0]
    scores = {pretty(n): float(p) for n, p in zip(checkpoint["class_names"], probabilities)}
    top, confidence = max(scores.items(), key=lambda item: item[1])

    message = f"### Top diagnosis: {top}\nModel probability: {confidence:.1%}"
    if confidence < LOW_CONFIDENCE:
        message += "\n\n**Low confidence.** Try a sharper photo of a single leaf."
    if checkpoint.get("synthetic") or not checkpoint["pretrained"]:
        message += "\n\n**Test model only:** its output is not a real diagnosis."
    return scores, message


def build_demo() -> gr.Blocks:
    """Assemble the interface."""
    with gr.Blocks(title="Crop Leaf-Disease Classifier") as demo:
        gr.Markdown(
            "# Egyptian Crop Leaf-Disease Classifier\n"
            "A research demo, not agronomic advice. The model always picks one of its "
            "trained classes, even for an unrelated photo."
        )
        with gr.Row():
            image = gr.Image(type="pil", label="Leaf image")
            with gr.Column():
                diagnosis = gr.Markdown()
                label = gr.Label(num_top_classes=5, label="Class probabilities")
        button = gr.Button("Diagnose", variant="primary")
        button.click(diagnose, inputs=image, outputs=[label, diagnosis], api_name="diagnose")
    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.launch()
