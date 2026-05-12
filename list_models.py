from google import genai
import os

GEMINI_API_KEY = "AIzaSyCBJ4WRlJf81xJxuzi5_Tdu2uXSMC_MgAE"
client = genai.Client(api_key=GEMINI_API_KEY)

try:
    with open('models_list.txt', 'w') as f:
        for model in client.models.list():
            print(model.name)
            f.write(model.name + '\n')
except Exception as e:
    print(f"Error: {e}")
