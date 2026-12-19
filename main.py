from fastapi import FastAPI, UploadFile, File ,Request
from google import genai
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates 
from google.genai import types
from dotenv import load_dotenv
import os
import json                     

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("Gemini API key not found!")

client = genai.Client(api_key=GEMINI_API_KEY)
app = FastAPI()

app.mount("/static",StaticFiles(directory="static"),name="static")
templates = Jinja2Templates(directory="templates")


@app.get("/",response_class=HTMLResponse)
def home(request:Request):
    return templates.TemplateResponse(request=request,name="index.html")

@app.get("/test-gemini")
def test_gemini():
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents="Say Hello! I am building an AI Resume Analyzer."
    )
    return {"response": response.text}

# NEW: the analysis prompt
ANALYSIS_PROMPT = """
You are an expert technical resume reviewer.

Read the attached resume carefully and analyze it. Return your answer as
STRICT JSON ONLY — no markdown, no code fences, no extra commentary —
matching exactly this structure:

{
  "candidate_name": "string",
  "overall_score": 0-100,
  "summary": "a 2-3 sentence overall assessment",
  "key_skills_found": ["skill1", "skill2"],
  "missing_or_weak_areas": ["area1", "area2"],
  "suggestions": ["suggestion1", "suggestion2", "suggestion3"]
}

Rules:
- overall_score reflects clarity, structure, and strength of experience
- Be specific and practical in suggestions
- Return ONLY the JSON object, nothing else
"""

# CHANGED: this route now analyzes instead of copying text
@app.post("/upload-resume")
async def upload_resume(file: UploadFile = File(...)):
    pdf_bytes = await file.read()

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=[
            types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"),
            ANALYSIS_PROMPT
        ]
    )

    raw_text = response.text.strip()

    # Remove markdown fences if Gemini adds them anyway
    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`")
        raw_text = raw_text.replace("json", "", 1).strip()

    try:
        analysis = json.loads(raw_text)
    except json.JSONDecodeError:
        return {"error": "Could not parse LLM response as JSON", "raw_response": raw_text}

    return {"filename": file.filename, "analysis": analysis}
    


