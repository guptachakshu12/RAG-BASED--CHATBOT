
import streamlit as st
from datetime import datetime, timezone

from load_documents import get_document_database


def get_chat_collection():
    return get_document_database()["chat_history"]


def save_chat(query, answer):
    collection = get_chat_collection()

    chat_record = {
        "query": query,
        "answer": answer,
        "timestamp": datetime.now(timezone.utc)
    }

    collection.insert_one(chat_record)

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    st.session_state.chat_history.append({
        "query": query,
        "answer": answer
    })


def load_chat_history():
    collection = get_chat_collection()

    chats = collection.find().sort("timestamp", 1)

    st.session_state.chat_history = [
        {
            "query": chat["query"],
            "answer": chat["answer"]
        }
        for chat in chats
    ]

    return st.session_state.chat_history


def show_chat():
    if "chat_history" in st.session_state:
        for i, chat in enumerate(st.session_state.chat_history):
            with st.expander(f"Q{i+1}: {chat['query']}"):
                st.write(chat["answer"])


def export_chat():
    if "chat_history" not in st.session_state:
        return ""

    text = ""

    for chat in st.session_state.chat_history:
        text += f"Q: {chat['query']}\nA: {chat['answer']}\n\n"

    return text
