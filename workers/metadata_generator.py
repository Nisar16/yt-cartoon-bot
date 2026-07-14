
from config.settings import GROQ_API_KEY, OPENROUTER_API_KEY

import json
import re
from groq import Groq
from openai import OpenAI

# 🔐 API clients
groq_client = Groq(api_key= GROQ_API_KEY)

openrouter_client = OpenAI(
    api_key=OPENROUTER_API_KEY, 
    base_url="https://openrouter.ai/api/v1"
)


def build_prompt(clip_text):
    return f"""
    You are a YouTube Shorts SEO engine.

    Return ONLY valid JSON.

    CRITICAL RULES:
    - NO newline characters inside strings
    - NO markdown
    - NO extra text
    - Escape all quotes properly
    - MUST be valid JSON parsable by Python json.loads()

    FORMAT:
    {{
    "title": "string",
    "description": "string",
    "hashtags": ["tag1", "tag2", "tag3"]
    }}

    Requirements:
    - Title: max 8 words
    - Description: max 2 lines (single string)
    - 5–8 hashtags
    - SEO optimized for YouTube Shorts
    - Monetization safe

    CONTENT:
    {clip_text}
    """


# ==========================================
# 🔥 CLEAN JSON FUNCTION (VERY IMPORTANT)
# ==========================================
def extract_json(text):
    try:
        # Remove markdown ```json ```
        text = re.sub(r"```json|```", "", text)

        # Extract first JSON block
        match = re.search(r"\{.*\}", text, re.DOTALL)

        if match:
            return json.loads(match.group())
    except Exception as e:
        print("JSON parsing failed:", e)

    return None


# ==========================================
# 🚀 METADATA GENERATOR
# ==========================================
def generate_metadata(clip_text):

    prompt = build_prompt(clip_text)

    # 🔥 TRY GROQ FIRST
    try:
        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
        )

        raw = response.choices[0].message.content
        parsed = extract_json(raw)

        if parsed:
            return parsed
        else:
            print("Groq returned invalid JSON, trying fallback...")

    except Exception as e:
        print("Groq failed:", e)

    # 🔄 FALLBACK → OPENROUTER
    try:
        response = openrouter_client.chat.completions.create(
            model="meta-llama/llama-3.1-8b-instruct",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
        )

        raw = response.choices[0].message.content
        parsed = extract_json(raw)

        if parsed:
            return parsed
        else:
            print("OpenRouter also returned invalid JSON")

    except Exception as e:
        print("OpenRouter failed:", e)

    return None


# ==========================================
# 💾 SAVE METADATA
# ==========================================
def save_metadata(video_id, index, metadata, output_dir):

    if metadata is None:
        metadata = {
            "title": f"Part {index+1}",
            "description": "Watch till the end!",
            "hashtags": ["#shorts"]
        }

    path = f"{output_dir}/{video_id}_short_{index+1}.json"

    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    print(f"Metadata saved: {path}")