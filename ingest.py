import os
import csv
import json
import logging
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import chromadb
from sentence_transformers import SentenceTransformer
from litellm import completion

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

load_dotenv()

LLM_MODEL = os.getenv("LLM_MODEL", "nvidia/meta/llama3-70b-instruct")
# For litellm to use NVIDIA NIM, you just need NVIDIA_API_KEY env var
# litellm will automatically pick it up if it's passed as api_key or via env

# ChromaDB Setup
chroma_client = chromadb.PersistentClient(path="checkpoints/chroma_db")
topic_collection = chroma_client.get_or_create_collection(name="topic_summaries")
chunk_collection = chroma_client.get_or_create_collection(name="raw_chunks")
checkpoint_collection = chroma_client.get_or_create_collection(name="checkpoints")

# Embedding Model Setup
embedder = SentenceTransformer("all-MiniLM-L6-v2")

def get_llm_summary(text: str, prompt: str) -> str:
    messages = [
        {"role": "system", "content": "You are a helpful assistant that summarizes conversations."},
        {"role": "user", "content": f"{prompt}\n\nConversation:\n{text}"}
    ]
    try:
        response = completion(
            model=LLM_MODEL,
            messages=messages,
        )
        return response.choices[0].message.content
    except Exception as e:
        logging.error(f"Error calling LLM: {e}")
        return "Summary generation failed."

def parse_csv(filepath: str, max_conversations: int = 50):
    messages = []
    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for day_idx, row in enumerate(reader):
            if day_idx >= max_conversations:
                break
            if not row:
                continue
            conversation_text = row[0]
            lines = conversation_text.strip().split("\n")
            for line in lines:
                if ": " in line:
                    speaker, text = line.split(": ", 1)
                    messages.append({
                        "msg_index": len(messages),
                        "speaker": speaker,
                        "text": text,
                        "day": day_idx
                    })
    return messages

def main():
    messages = parse_csv("data/conversations.csv", max_conversations=50) # Limit for testing
    logging.info(f"Parsed {len(messages)} messages.")
    
    if not messages:
        logging.warning("No messages found.")
        return

    # Group into chunks of 10
    CHUNK_SIZE = 10
    chunks = []
    for i in range(0, len(messages), CHUNK_SIZE):
        chunk_msgs = messages[i:i+CHUNK_SIZE]
        chunk_text = "\n".join([f"{m['speaker']}: {m['text']}" for m in chunk_msgs])
        chunks.append({
            "chunk_id": i // CHUNK_SIZE,
            "start_msg": chunk_msgs[0]["msg_index"],
            "end_msg": chunk_msgs[-1]["msg_index"],
            "text": chunk_text,
            "messages": chunk_msgs
        })

    logging.info(f"Created {len(chunks)} chunks.")

    # Topic Detection using TF-IDF
    corpus = [c["text"] for c in chunks]
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(corpus)
    
    topics = []
    current_topic_chunks = [chunks[0]]
    topic_start_idx = 0
    
    for i in range(1, len(chunks)):
        sim = cosine_similarity(tfidf_matrix[i-1], tfidf_matrix[i])[0][0]
        if sim < 0.35: # Topic boundary
            topics.append({
                "topic_id": len(topics),
                "chunks": current_topic_chunks,
                "start_msg": current_topic_chunks[0]["start_msg"],
                "end_msg": current_topic_chunks[-1]["end_msg"]
            })
            current_topic_chunks = [chunks[i]]
            topic_start_idx = i
        else:
            current_topic_chunks.append(chunks[i])
            
    # Add last topic
    if current_topic_chunks:
        topics.append({
            "topic_id": len(topics),
            "chunks": current_topic_chunks,
            "start_msg": current_topic_chunks[0]["start_msg"],
            "end_msg": current_topic_chunks[-1]["end_msg"]
        })

    logging.info(f"Detected {len(topics)} topics.")

    # Process Topics (Summarize and Store)
    for t in topics:
        topic_text = "\n".join([c["text"] for c in t["chunks"]])
        summary = get_llm_summary(topic_text, "Summarize the following conversation segment briefly, capturing the main topic and key points.")
        t["summary"] = summary
        
        # Embed and store
        emb = embedder.encode(summary).tolist()
        topic_collection.add(
            ids=[f"topic_{t['topic_id']}"],
            embeddings=[emb],
            documents=[summary],
            metadatas=[{"start_msg": t["start_msg"], "end_msg": t["end_msg"], "topic_id": t["topic_id"]}]
        )

    logging.info("Stored topics in ChromaDB.")

    # Store Raw Chunks
    for c in chunks:
        emb = embedder.encode(c["text"]).tolist()
        chunk_collection.add(
            ids=[f"chunk_{c['chunk_id']}"],
            embeddings=[emb],
            documents=[c["text"]],
            metadatas=[{"start_msg": c["start_msg"], "end_msg": c["end_msg"]}]
        )
        
    logging.info("Stored raw chunks in ChromaDB.")

    # 100-Message Checkpoints
    # Create groups of 100 messages (10 chunks)
    CHECKPOINT_SIZE = 100
    checkpoints = []
    for i in range(0, len(messages), CHECKPOINT_SIZE):
        checkpoint_msgs = messages[i:i+CHECKPOINT_SIZE]
        checkpoint_text = "\n".join([f"{m['speaker']}: {m['text']}" for m in checkpoint_msgs])
        checkpoints.append({
            "checkpoint_id": i // CHECKPOINT_SIZE,
            "start_msg": checkpoint_msgs[0]["msg_index"],
            "end_msg": checkpoint_msgs[-1]["msg_index"],
            "text": checkpoint_text
        })
        
    for cp in checkpoints:
        summary = get_llm_summary(cp["text"], "Provide a rolling summary of this 100-message conversation segment.")
        emb = embedder.encode(summary).tolist()
        checkpoint_collection.add(
            ids=[f"checkpoint_{cp['checkpoint_id']}"],
            embeddings=[emb],
            documents=[summary],
            metadatas=[{"start_msg": cp["start_msg"], "end_msg": cp["end_msg"]}]
        )

    logging.info(f"Processed and stored {len(checkpoints)} 100-message checkpoints.")
    logging.info("Ingestion complete.")

if __name__ == "__main__":
    main()
