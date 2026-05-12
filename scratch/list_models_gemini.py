from google import genai

GEMINI_API_KEY = "AIzaSyCBJ4WRlJf81xJxuzi5_Tdu2uXSMC_MgAE"
client = genai.Client(api_key=GEMINI_API_KEY)

try:
    print("Available models:")
    for m in client.models.list():
        print(f"- {m.name}")
except Exception as e:
    print(f"Error: {e}")
