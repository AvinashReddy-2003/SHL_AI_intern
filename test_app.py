import requests
import json

BASE_URL = "http://127.0.0.1:8000"

def test_health():
    res = requests.get(f"{BASE_URL}/health")
    print("Health Check:", res.json())

def test_chat():
    messages = [
        {"role": "user", "content": "I am looking for a Java developer assessment."}
    ]
    res = requests.post(f"{BASE_URL}/chat", json={"messages": messages})
    print("\nChat Response:")
    print(json.dumps(res.json(), indent=2))

if __name__ == "__main__":
    try:
        test_health()
        test_chat()
    except requests.exceptions.ConnectionError:
        print(f"Error: Could not connect to {BASE_URL}. Ensure the FastAPI server is running via 'uvicorn main:app --reload'.")
