from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
import torch
import os


# Load TrOCR model (printed + handwritten)
# Use BASE for better accuracy, SMALL for speed
MODEL_NAME = "microsoft/trocr-base-handwritten"

processor = TrOCRProcessor.from_pretrained(MODEL_NAME)
model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)


def extract_text_from_image(image_path: str) -> str:
    """
    Extract text from printed or handwritten images using TrOCR.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = Image.open(image_path).convert("RGB")

    pixel_values = processor(images=image, return_tensors="pt").pixel_values
    pixel_values = pixel_values.to(device)

    with torch.no_grad():
        generated_ids = model.generate(pixel_values)

    text = processor.batch_decode(
        generated_ids, skip_special_tokens=True
    )[0]

    return text.strip()
