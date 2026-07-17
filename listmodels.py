"""
Small helper script — run this any time you get a "model not found" error.
It prints every model your API key can access, and what each one supports
(e.g. embedContent, generateContent), so you can pick correct, current names.
"""

import os
from google import genai
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

for model in client.models.list():
    print(model.name, "->", model.supported_actions)