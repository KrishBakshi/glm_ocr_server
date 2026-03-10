"""
GLM-OCR microservice.

Runs inside Docker with transformers 5.x, isolated from the main app's
rfdetr/transformers 4.x environment. Accepts a base64-encoded image and
returns the OCR text recognised by zai-org/GLM-OCR.
"""

import base64
import io
import os

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_PATH = os.getenv("GLM_MODEL_PATH", "zai-org/GLM-OCR")

app = FastAPI(title="GLM-OCR Service")

print(f"Loading GLM-OCR from {MODEL_PATH} ...")
processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_PATH,
    dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)
print(f"GLM-OCR ready on device: {model.device}")


class OCRRequest(BaseModel):
    image_b64: str  # base64-encoded PNG/JPEG bytes


class OCRResponse(BaseModel):
    text: str
    success: bool
    error: str = ""


@app.post("/ocr", response_model=OCRResponse)
def ocr(req: OCRRequest):
    try:
        img_bytes = base64.b64decode(req.image_b64)
        pil_image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}")

    try:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "url": pil_image},
                    {"type": "text", "text": "Text Recognition:"},
                ],
            }
        ]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)

        generated_ids = model.generate(**inputs, max_new_tokens=8192)
        output_text = processor.decode(
            generated_ids[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )
        result = output_text.strip().replace(".", "").replace("|", "")

        return OCRResponse(text=result, success=True)

    except Exception as e:
        return OCRResponse(text="", success=False, error=str(e))


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_PATH, "device": str(model.device)}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8100)