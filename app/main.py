# app/main.py
import io
from datetime import datetime
from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image
import numpy as np
import tensorflow as tf

IMG_SIZE = (224, 224)
CLASS_NAMES = ["glass", "metal", "paper", "plastic"]

app = FastAPI()
app.mount("/static", StaticFiles(directory="app/static"), name="static")
templates = Jinja2Templates(directory="app/templates")

model = tf.keras.models.load_model("models/best_model.h5")

# store predictions in memory for simple dashboard
stats = {c: 0 for c in CLASS_NAMES}
history = []

def preprocess_image(file_bytes):
    image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    image = image.resize(IMG_SIZE)
    arr = np.array(image).astype("float32")
    arr = tf.keras.applications.efficientnet.preprocess_input(arr)
    arr = np.expand_dims(arr, axis=0)
    return arr

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    total = sum(stats.values())
    distribution = {k: (v, (v / total * 100 if total > 0 else 0.0)) for k, v in stats.items()}
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "prediction": None,
            "confidence": None,
            "distribution": distribution,
            "history": history[-10:],
        },
    )

@app.post("/predict", response_class=HTMLResponse)
async def predict(request: Request, file: UploadFile = File(...)):
    bytes_data = await file.read()
    img = preprocess_image(bytes_data)
    probs = model.predict(img)[0]
    idx = int(np.argmax(probs))
    predicted = CLASS_NAMES[idx]
    confidence = float(probs[idx]) * 100.0

    stats[predicted] += 1
    history.append(
        {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "class": predicted,
            "confidence": f"{confidence:.1f}%",
        }
    )

    total = sum(stats.values())
    distribution = {k: (v, (v / total * 100 if total > 0 else 0.0)) for k, v in stats.items()}

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "prediction": predicted,
            "confidence": f"{confidence:.1f}%",
            "distribution": distribution,
            "history": history[-10:],
        },
    )
