from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline

# Inisialisasi aplikasi untuk YOM Network verifiable compute
app = FastAPI(
    title="YOM Inference API",
    description="Lightweight Text Generation Node",
    version="1.0"
)

# Memuat model yang ringan dan efisien
print("Memuat model...")
generator = pipeline("text-generation", model="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
print("Model siap!")

class PromptRequest(BaseModel):
    prompt: str
    max_length: int = 50

@app.post("/generate")
def generate_text(request: PromptRequest):
    # Proses inferensi
    result = generator(request.prompt, max_length=request.max_length, num_return_sequences=1)
    return {"response": result[0]["generated_text"]}

@app.get("/health")
def health_check():
    return {"status": "aktif", "pesan": "Node berjalan optimal"}