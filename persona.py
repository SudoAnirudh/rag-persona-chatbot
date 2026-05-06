import os
import json
import logging
from litellm import completion
from ingest import parse_csv
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
load_dotenv()

LLM_MODEL = os.getenv("LLM_MODEL", "nvidia/meta/llama3-70b-instruct")

def extract_rule_based_traits(messages):
    """
    Extract simple rule-based traits like avg message length and emoji usage.
    """
    total_length = 0
    emoji_counts = {}
    
    # Simple list of common emojis to look for
    common_emojis = ["😊", "😂", "🤔", "👍", "❤️", "🔥", "✨"]
    
    for m in messages:
        text = m["text"]
        total_length += len(text)
        for e in common_emojis:
            if e in text:
                emoji_counts[e] = emoji_counts.get(e, 0) + 1
                
    avg_length = total_length / len(messages) if messages else 0
    
    return {
        "average_message_length": round(avg_length, 2),
        "frequently_used_emojis": [e for e, c in sorted(emoji_counts.items(), key=lambda x: x[1], reverse=True)[:3]]
    }

def extract_llm_persona(messages):
    """
    Use LLM to extract persona traits, habits, and facts.
    """
    text = "\n".join([f"{m['speaker']}: {m['text']}" for m in messages])
    
    prompt = """
    Based on the following conversation history, extract the persona of the primary users.
    Return a JSON object with three keys:
    - "habits": list of strings (e.g., routines, recurring actions)
    - "personality_traits": list of strings (e.g., cheerful, sarcastic, helpful)
    - "known_facts": list of strings (e.g., name, location, job, preferences)
    
    Only return valid JSON. Do not include markdown formatting or extra text.
    
    Conversation:
    """ + text[:15000]  # Limit context to avoid token overflow
    
    messages_payload = [
        {"role": "system", "content": "You are a helpful assistant that extracts persona information into JSON format."},
        {"role": "user", "content": prompt}
    ]
    
    try:
        response = completion(
            model=LLM_MODEL,
            messages=messages_payload,
            response_format={"type": "json_object"}
        )
        content = response.choices[0].message.content
        return json.loads(content)
    except Exception as e:
        logging.error(f"Failed to extract LLM persona: {e}")
        return {
            "habits": [],
            "personality_traits": [],
            "known_facts": []
        }

def main():
    # Use the first 100 conversations to build the initial persona
    messages = parse_csv("data/conversations.csv", max_conversations=100)
    
    if not messages:
        logging.error("No messages found to extract persona.")
        return
        
    logging.info("Extracting rule-based traits...")
    rule_based = extract_rule_based_traits(messages)
    
    logging.info("Extracting LLM-based persona traits...")
    llm_based = extract_llm_persona(messages)
    
    persona = {
        "rule_based_heuristics": rule_based,
        "extracted_persona": llm_based
    }
    
    with open("data/persona.json", "w") as f:
        json.dump(persona, f, indent=4)
        
    logging.info("Persona successfully saved to data/persona.json")

if __name__ == "__main__":
    main()
