from functools import cache

import torch
from langchain_core.tools import tool
from PIL import Image
from transformers import ViltForQuestionAnswering, ViltProcessor

CHECKPOINT = "dandelin/vilt-b32-finetuned-vqa"


@cache
def load_vision_model():
    return ViltProcessor.from_pretrained(CHECKPOINT), ViltForQuestionAnswering.from_pretrained(CHECKPOINT).eval()


@tool("vision-qa")
def vision_qa(image_path: str, question: str) -> str:
    """Answer a question about an image file."""
    processor, model = load_vision_model()
    with Image.open(image_path) as img:
        image = img.convert("RGB")
    inputs = processor(image, question, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    return model.config.id2label[logits.argmax(-1).item()]
