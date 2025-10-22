from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import torch
from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration,
    MarianMTModel,
    MarianTokenizer,
)
from PIL import Image
from io import BytesIO
import requests
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # em produção, substitua pelo domínio da sua extensão/backend
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ImagePayload(BaseModel):
    image: str


class BatchPayload(BaseModel):
    urls: List[str]


processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

translator_model = MarianMTModel.from_pretrained("rhaymison/opus-en-to-pt-translator")
translator_tokenizer = MarianTokenizer.from_pretrained(
    "rhaymison/opus-en-to-pt-translator"
)


@app.post("/caption")
async def read_root(payload: ImagePayload):
    # url = "https://s2.glbimg.com/siYTPc6TXfePlGMM4zU4YeZp-vg=/s.glbimg.com/jo/g1/f/original/2013/12/02/caocabeca4.jpg"
    # url = "https://pps.services.adobe.com/api/profile/266406745EDA1E9A0A495CBC@AdobeID/image/028d6b83-20f1-450a-aa3f-61727e387de7/115"
    url = payload.image
    response = requests.get(url)
    img = Image.open(BytesIO(response.content)).convert("RGB")

    try:
        inputs = processor(images=img, return_tensors="pt")

        with torch.no_grad():
            out = model.generate(**inputs)

        caption = processor.decode(out[0], skip_special_tokens=True)
        if caption:
            translate = translator_model.generate(
                **translator_tokenizer(caption, return_tensors="pt", padding=True)
            )

            print(translate)
            translated = translator_tokenizer.decode(
                translate[0], skip_special_tokens=True
            )
            for lixo in ["Name", "Título", "Descrição"]:
                translated = translated.replace(lixo, "").strip()

            return {"caption": f"Descrição da imagem: {translated}"}
        else:
            return {"caption": "Não foi possível gerar uma descrição."}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/captions_batch")
async def captions_batch(payload: BatchPayload):
    items = []
    for url in payload.urls:
        try:
            # buscar imagem (timeout para evitar travar)
            resp = requests.get(url, timeout=10)
            resp.raise_for_status()
            img = Image.open(BytesIO(resp.content)).convert("RGB")

            # gerar legenda
            inputs = processor(images=img, return_tensors="pt")
            with torch.no_grad():
                out = model.generate(**inputs)

            caption = processor.decode(out[0], skip_special_tokens=True)

            if caption:
                translate = translator_model.generate(
                    **translator_tokenizer(caption, return_tensors="pt", padding=True)
                )
                translated = translator_tokenizer.decode(
                    translate[0], skip_special_tokens=True
                )
                for lixo in ["Name", "Título", "Descrição"]:
                    translated = translated.replace(lixo, "").strip()

                desc = f"Descrição da imagem: {translated}"
            else:
                desc = "Não foi possível gerar uma descrição."
        except Exception as e:
            desc = None

        items.append({"url": url, "description": desc})

    return {"items": items}


# uv run uvicorn main:app --reload > lembrando de estar na pasta wwreader
