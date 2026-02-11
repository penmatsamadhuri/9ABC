from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline
import torch

# -----------------------------
# Load Open-Source GenAI Model
# -----------------------------
# (First run will download model, may take some time)

generator = pipeline(
    "text-generation",
    model="EleutherAI/gpt-neo-125M",
    device=0 if torch.cuda.is_available() else -1
)

# -----------------------------
# Create FastAPI App
# -----------------------------

app = FastAPI()

class InputData(BaseModel):
    topic: str
    doc_type: str


@app.get("/")
def home():
    return {"message": "🚀 ScriptForge GenAI is running successfully!"}


# -----------------------------
# Generate Endpoint
# -----------------------------

@app.post("/generate")
def generate(data: InputData):

    # Prompt Engineering based on doc_type
    if data.doc_type == "movie_script":
        instruction = f"""
You are a professional screenwriter.

Write an original and engaging movie script about: {data.topic}

Rules:
- Start directly with scene heading (INT./EXT.)
- Include dialogues
- Make it emotional and cinematic
- Do NOT repeat the topic
- Do NOT ask questions
- End with FADE OUT.
"""
    elif data.doc_type == "documentation":
        instruction = f"""
You are a technical documentation expert.

Write professional and structured documentation for: {data.topic}

Format strictly as:

1. Introduction
2. Problem Statement
3. System Architecture
4. Key Features
5. Working Mechanism
6. Advantages
7. Conclusion

Use clear headings and detailed explanation.
Do not write marketing language.
"""
    else:
        instruction = f"""
Write creative and high-quality content about: {data.topic}
"""

    # Generate text
    result = generator(
        instruction,
        max_new_tokens=400,
        do_sample=True,
        temperature=0.85,
        top_p=0.9,
        repetition_penalty=1.2
    )

    # Remove prompt from output
    output_text = result[0]["generated_text"].replace(instruction, "")

    return {"output": output_text.strip()}