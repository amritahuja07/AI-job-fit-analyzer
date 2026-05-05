from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from openai import OpenAI
import os
import json
from dotenv import load_dotenv

load_dotenv()

# Load once at startup — not inside any function
model = SentenceTransformer('all-MiniLM-L6-v2')
client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))


def compute_match_score(resume: str, job_desc: str) -> float:
    """Returns similarity score between 0.0 and 1.0."""
    vec_r = model.encode([resume])
    vec_j = model.encode([job_desc])
    score = cosine_similarity(vec_r, vec_j)[0][0]
    return float(max(0.0, min(1.0, score)))


def get_gap_analysis(resume: str, job_desc: str) -> dict:
    """Calls OpenAI to find missing keywords and suggest improved bullets."""
    prompt = f"""You are a resume expert. Compare this resume and job description.

RESUME:
{resume}

JOB DESCRIPTION:
{job_desc}

Return JSON with exactly two keys:
- "missing_keywords": list of 5-8 important keywords from the job description not in the resume
- "improved_bullets": list of 3 improved resume bullet points tailored to this job

Respond with valid JSON only. No explanation, no markdown."""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )

    raw = response.choices[0].message.content
    return json.loads(raw)