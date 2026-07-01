import os
from dotenv import load_dotenv
import google.generativeai as genai

# Load environment variables from .env
load_dotenv()

# Get Gemini API key from environment
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError(
        "GEMINI_API_KEY not found. Please create a .env file with your API key."
    )

genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel("gemini-1.5-flash")


def get_sign_explanation(sign_name: str, confidence: float) -> dict:
    """
    Calls Gemini API to explain the detected traffic sign.
    Returns a dict with meaning, importance, and recommended action.
    """

    prompt = f"""
You are a driving instructor AI assistant.

A traffic sign has been detected: "{sign_name.replace('_', ' ').upper()}"
Detection confidence: {confidence:.1f}%

Please provide a structured response with exactly these 3 sections:

1. MEANING: What does this traffic sign mean? (1-2 sentences)
2. IMPORTANCE: Why is this sign important for road safety? (1-2 sentences)
3. ACTION: What should the driver do immediately upon seeing this sign? (1-2 sentences)

Keep it clear, simple, and practical for a driver.
"""

    try:
        response = model.generate_content(prompt)
        raw_text = response.text

        # Parse the 3 sections from Gemini's response
        result = {
            "meaning": "",
            "importance": "",
            "action": "",
            "raw": raw_text
        }

        lines = raw_text.split("\n")
        current_key = None

        for line in lines:
            line = line.strip()

            if not line:
                continue

            if "MEANING" in line.upper():
                current_key = "meaning"
                after = line.split(":", 1)[-1].strip()
                if after and after.upper() != "MEANING":
                    result["meaning"] += after + " "

            elif "IMPORTANCE" in line.upper():
                current_key = "importance"
                after = line.split(":", 1)[-1].strip()
                if after and after.upper() != "IMPORTANCE":
                    result["importance"] += after + " "

            elif "ACTION" in line.upper():
                current_key = "action"
                after = line.split(":", 1)[-1].strip()
                if after and after.upper() != "ACTION":
                    result["action"] += after + " "

            elif current_key:
                result[current_key] += line + " "

        # Clean whitespace
        for key in ["meaning", "importance", "action"]:
            result[key] = result[key].strip()

            if not result[key]:
                result[key] = "See full explanation below."

        return result

    except Exception as e:
        return {
            "meaning": f"This is a {sign_name.replace('_', ' ')} sign.",
            "importance": "This sign is critical for road safety.",
            "action": "Follow the sign instructions immediately.",
            "raw": f"[Gemini unavailable: {str(e)}]"
        }


# Quick test
if __name__ == "__main__":
    result = get_sign_explanation("stop", 97.5)

    print("\n🤖 Gemini AI Explanation:")
    print(f"📖 Meaning    : {result['meaning']}")
    print(f"⚠️ Importance : {result['importance']}")
    print(f"🚗 Action     : {result['action']}")