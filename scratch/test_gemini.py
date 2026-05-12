from google import genai
import os

GEMINI_API_KEY = "AIzaSyCBJ4WRlJf81xJxuzi5_Tdu2uXSMC_MgAE"
try:
    client = genai.Client(api_key=GEMINI_API_KEY)
    chat = client.chats.create(model="gemini-2.0-flash")
    response = chat.send_message("Hello, how are you?")
    print(f"Response: {response.text}")
except Exception as e:
    print(f"Error: {e}")
