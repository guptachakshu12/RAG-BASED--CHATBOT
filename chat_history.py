
import streamlit as st
from datetime import datetime, timezone

from load_documents import get_document_database


# ============================================================
# MONGODB CHAT HISTORY
# ============================================================

def get_chat_collection():

    return get_document_database()["chat_history"]


# ============================================================
# SAVE CHAT
# ============================================================

def save_chat(query, answer):

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Chat query cannot be empty.")

    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Chat answer cannot be empty.")

    query = query.strip()
    answer = answer.strip()

    chat_record = {
        "query": query,
        "answer": answer,
        "timestamp": datetime.now(timezone.utc)
    }

    # Save to MongoDB first.
    get_chat_collection().insert_one(chat_record)

    # Synchronize Streamlit session history.
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    st.session_state.chat_history.append({
        "query": query,
        "answer": answer
    })


# ============================================================
# LOAD CHAT HISTORY
# ============================================================

def load_chat_history(limit=100):

    if (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or limit <= 0
    ):
        raise ValueError(
            "History limit must be a positive integer."
        )

    collection = get_chat_collection()

    chats = collection.find(
        {},
        {
            "_id": 0,
            "query": 1,
            "answer": 1,
            "timestamp": 1
        }
    ).sort([
        ("timestamp", -1),
        ("_id", -1)
    ]).limit(limit)

    history = []

    for chat in chats:

        query = chat.get("query")
        answer = chat.get("answer")

        if (
            isinstance(query, str)
            and isinstance(answer, str)
        ):

            history.append({
                "query": query,
                "answer": answer
            })

    # Restore chronological order.
    history.reverse()

    # Update Streamlit session state.
    st.session_state.chat_history = history

    return history


# ============================================================
# DISPLAY CHAT HISTORY
# ============================================================

def show_chat():

    history = st.session_state.get(
        "chat_history",
        []
    )

    if not history:

        st.info("No chat history available.")

        return

    for i, chat in enumerate(history):

        query = chat.get("query", "")
        answer = chat.get("answer", "")

        with st.expander(
            f"Q{i + 1}: {query}"
        ):

            st.write(answer)


# ============================================================
# EXPORT CHAT HISTORY
# ============================================================

def export_chat():

    history = st.session_state.get(
        "chat_history",
        []
    )

    if not history:
        return ""

    exported_messages = []

    for chat in history:

        query = chat.get("query", "")
        answer = chat.get("answer", "")

        exported_messages.append(
            f"Q: {query}\nA: {answer}"
        )

    return "\n\n".join(exported_messages)


# ============================================================
# CLEAR CHAT HISTORY
# ============================================================

def clear_chat_history():

    collection = get_chat_collection()
    collection.delete_many({})

    st.session_state.chat_history = []
    st.session_state.history = []
