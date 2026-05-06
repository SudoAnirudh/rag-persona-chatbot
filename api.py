import os
import json
import logging
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from litellm import completion
from retriever import Retriever
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO)
load_dotenv()

app = FastAPI(title="RAG Persona Chatbot API")
LLM_MODEL = os.getenv("LLM_MODEL", "nvidia/meta/llama3-70b-instruct")

retriever = Retriever()

# Load Persona
PERSONA_PATH = "data/persona.json"
persona_data = {}
if os.path.exists(PERSONA_PATH):
    with open(PERSONA_PATH, "r") as f:
        persona_data = json.load(f)

class ChatRequest(BaseModel):
    message: str

def build_system_prompt() -> str:
    # Build persona string
    persona_str = "You are acting as the primary persona from the following extracted traits:\n\n"
    
    if "extracted_persona" in persona_data:
        ep = persona_data["extracted_persona"]
        if ep.get("personality_traits"):
            persona_str += "Personality Traits: " + ", ".join(ep["personality_traits"]) + "\n"
        if ep.get("habits"):
            persona_str += "Habits: " + ", ".join(ep["habits"]) + "\n"
        if ep.get("known_facts"):
            persona_str += "Known Facts: " + ", ".join(ep["known_facts"]) + "\n"
            
    if "rule_based_heuristics" in persona_data:
        rb = persona_data["rule_based_heuristics"]
        persona_str += f"You should occasionally use emojis like: {', '.join(rb.get('frequently_used_emojis', []))}\n"
        persona_str += f"Your average message length historically is around {rb.get('average_message_length', 'unknown')} characters. Try to keep responses concise if appropriate.\n"
        
    prompt = f"""
{persona_str}

You must respond to the user in this persona. 
Use the provided retrieved context from past conversations if it's relevant to answer the user's message.
Do not break character.
"""
    return prompt

@app.post("/chat")
def chat_endpoint(req: ChatRequest):
    try:
        user_message = req.message
        
        # Retrieve context
        past_context = retriever.retrieve_context(user_message, top_k_topics=2)
        
        # Build prompt
        system_prompt = build_system_prompt()
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Past Conversation Context:\n{past_context}\n\nUser Message: {user_message}"}
        ]
        
        response = completion(
            model=LLM_MODEL,
            messages=messages
        )
        
        reply = response.choices[0].message.content
        return {"reply": reply}
        
    except Exception as e:
        logging.error(f"Error in chat endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))
