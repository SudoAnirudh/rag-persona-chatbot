import streamlit as st
import requests
import os

API_URL = os.getenv("API_URL", "http://localhost:8000/chat")

st.set_page_config(page_title="RAG Persona Chatbot", page_icon="🤖")

st.title("🤖 RAG Persona Chatbot")
st.write("Chat with the persona extracted from historical conversations!")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# React to user input
if prompt := st.chat_input("What is up?"):
    # Display user message in chat message container
    st.chat_message("user").markdown(prompt)
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Call API
    try:
        response = requests.post(API_URL, json={"message": prompt})
        if response.status_code == 200:
            reply = response.json().get("reply", "No reply received.")
        else:
            reply = f"Error: {response.status_code} - {response.text}"
    except Exception as e:
        reply = f"Failed to connect to API: {e}"

    # Display assistant response in chat message container
    with st.chat_message("assistant"):
        st.markdown(reply)
    # Add assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": reply})
