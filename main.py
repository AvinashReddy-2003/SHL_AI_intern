from fastapi import FastAPI, Request
from pydantic import BaseModel, Field
from typing import List, Dict, Any
from agent import generate_chat_response

app = FastAPI(title="SHL Conversational Agent")

class ChatRequest(BaseModel):
    messages: List[Dict[str, str]]

@app.get("/health")
async def health_check():
    return {"status": "ok"}

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    # Pass the messages to the agent
    response_data = generate_chat_response(request.messages)
    
    # Ensure schema exactly matches
    return {
        "reply": response_data.get("reply", ""),
        "recommendations": response_data.get("recommendations", []),
        "end_of_conversation": response_data.get("end_of_conversation", False)
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
