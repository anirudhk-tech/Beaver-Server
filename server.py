import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
if not API_KEY:
    raise RuntimeError("Set GEMINI_API_KEY")

genai.configure(api_key=API_KEY)
model = genai.GenerativeModel(MODEL)

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

class AnswerReq(BaseModel):
    q: str

class AnswerResp(BaseModel):
    answer: str

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/answer", response_model=AnswerResp)
def answer(req: AnswerReq):

    q = (req.q or "").strip()
    if not q:
        raise HTTPException(400, "missing q")
    
    prompt = f"You are a intelligent Beaver companion that answers users questions. Answer concisely.\n\nUser: {q}"

    try:
        resp = model.generate_content(
            prompt,
            generation_config={"temperature": 0.3, "max_output_tokens": 300},
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"upstream error: {e}")

    text = (getattr(resp, "text", "") or "").strip()
    if not text:
        raise HTTPException(502, "no answer")
    return {"answer": text}
