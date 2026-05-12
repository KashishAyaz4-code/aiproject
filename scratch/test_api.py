import requests

url = "http://127.0.0.1:5000/api/chat"
payload = {"message": "Hello"}
try:
    response = requests.post(url, json=payload, timeout=10)
    print(f"Status Code: {response.status_code}")
    print(f"Response Body: {response.text}")
except Exception as e:
    print(f"Error: {e}")
