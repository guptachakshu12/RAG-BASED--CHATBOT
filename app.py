
import html
import streamlit as st

from load_documents import (
    load_documents,
    save_original_document,
    delete_original_document,
    delete_original_document_by_id,
    delete_document_chunks_by_batch,
    commit_document_batch,
    retrieve_relevant_documents,
)

from gemini import generate_response
from utils import load_env

from document_manager import (
    list_documents,
    remove_document,
)

from chat_history import (
    save_chat,
    export_chat,
    load_chat_history,
    clear_chat_history,
)


# ============================================================
# LOAD ENVIRONMENT
# ============================================================

load_env()


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="RAG Based Document Q&A",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    body, .stApp {
        background: #121212;
        color: #e0e0e0;
        font-family: 'Segoe UI', sans-serif;
    }

    h1 {
        background: linear-gradient(
            90deg,
            #1e90ff,
            #00c6ff,
            #8a2be2,
            #ff69b4
        );
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .stFileUploader > div {
        background-color: #2a2a2a;
        border-radius: 10px;
        padding: 10px;
        color: #e0e0e0;
    }

    .stTextInput input {
        background-color: #1e1e1e !important;
        color: #ffffff !important;
        border-radius: 12px;
        padding: 12px;
        font-size: 16px;
        border: 1px solid #444;
    }

    [data-testid="stChatInput"] {
        background: transparent !important;
        border: none !important;
        padding: 0 !important;
    }

    [data-testid="stChatInput"] > div {
        background-color: #1e1e1e !important;
        border: 1px solid #444 !important;
        border-radius: 14px !important;
    }

    [data-testid="stChatInput"] textarea {
        background-color: transparent !important;
        color: #ffffff !important;
        font-size: 16px !important;
    }

    [data-testid="stChatInput"] textarea::placeholder {
        color: #999999 !important;
        opacity: 1 !important;
    }

    [data-testid="stChatInput"] textarea:focus {
        color: #ffffff !important;
    }

    .stButton button {
        background: linear-gradient(
            90deg,
            #1e90ff,
            #00c6ff
        );
        color: white;
        font-weight: bold;
        border-radius: 12px;
        padding: 10px 25px;
        border: none;
    }

    .chat-container {
        border-radius: 15px;
        padding: 15px;
        margin-bottom: 12px;
        box-shadow: 0px 3px 8px rgba(0,0,0,0.4);
        max-width: 80%;
        overflow-wrap: anywhere;
        white-space: pre-wrap;
    }

    .chat-user {
        background-color: #2a2a2a;
        border-left: 5px solid #1e90ff;
        margin-left: auto;
        text-align: right;
    }

    .chat-bot {
        background-color: #333333;
        border-left: 5px solid #00c6ff;
        margin-right: auto;
        text-align: left;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SAFE CHAT MESSAGE RENDERING
# ============================================================


def render_chat_message(message, role):
    """
    Safely render user and bot messages as HTML.
    Escape dynamic content to prevent HTML injection.
    """

    safe_message = html.escape(
        str(message),
        quote=True,
    )

    if role == "user":
        css_class = "chat-user"
        label = "You:"

    elif role == "bot":
        css_class = "chat-bot"
        label = "Chatbot:"

    else:
        raise ValueError("Invalid chat message role.")

    st.markdown(
        f'<div class="chat-container {css_class}">'
        f'<strong>{label}</strong> {safe_message}'
        f'</div>',
        unsafe_allow_html=True,
    )



# ============================================================
# SESSION STATE
# ============================================================

def initialize_session_state():

    if "history" not in st.session_state:

        st.session_state.history = []

        # Load persisted MongoDB conversations.
        persisted_chats = load_chat_history()

        for chat in persisted_chats:

            st.session_state.history.extend([
                {"user": chat["query"]},
                {"bot": chat["answer"]},
            ])

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if "doc_list" not in st.session_state:
        st.session_state.doc_list = []

    if "processed_files" not in st.session_state:
        st.session_state.processed_files = set()

    if "removed_files" not in st.session_state:
        st.session_state.removed_files = set()

    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0


# ============================================================
# MAIN
# ============================================================

def main():

    initialize_session_state()

    st.title("RAG Based Document Q&A ChatBot 🤖")

    # ========================================================
    # SIDEBAR - UPLOAD
    # ========================================================

    st.sidebar.header("Upload Documents 📂")

    uploaded_files = st.sidebar.file_uploader(
        "Upload .txt, .pdf, .docx, .xlsx files",
        type=["txt", "pdf", "docx", "xlsx"],
        accept_multiple_files=True,
        key=f"document_uploader_{st.session_state.uploader_key}",
    )

    # ========================================================
    # PROCESS NEW FILES
    # ========================================================

    if uploaded_files:

        new_files = []

        for uploaded_file in uploaded_files:

            filename = uploaded_file.name

            if (
                filename not in st.session_state.processed_files
                and filename not in st.session_state.removed_files
            ):
                new_files.append(uploaded_file)

        if new_files:

            successful_uploads = 0
            failed_uploads = 0

            for uploaded_file in new_files:

                filename = uploaded_file.name
                file_bytes = uploaded_file.getvalue()

                batch_info = None
                original_file_id = None

                try:

                    # Step 1: Extract, embed and insert new chunks.
                    batch_info = load_documents(
                        file_bytes=file_bytes,
                        document_name=filename,
                    )

                    # Step 2: Save original document in GridFS.
                    original_file_id = save_original_document(
                        file_bytes,
                        filename,
                        replace_existing=False,
                    )

                    # Step 3: Commit new chunk batch.
                    commit_document_batch(
                        filename,
                        batch_info["batch_id"],
                    )

                except Exception as upload_error:

                    rollback_errors = []

                    rollback_batch_id = (
                        batch_info.get("batch_id")
                        if batch_info
                        else getattr(
                            upload_error,
                            "batch_id",
                            None,
                        )
                    )

                    # Roll back newly inserted chunks.
                    if rollback_batch_id:

                        try:
                            delete_document_chunks_by_batch(
                                rollback_batch_id
                            )

                        except Exception as rollback_error:

                            rollback_errors.append(
                                f"Chunk rollback failed: {rollback_error}"
                            )

                    # Roll back newly uploaded original.
                    if original_file_id is not None:

                        try:
                            delete_original_document_by_id(
                                original_file_id
                            )

                        except Exception as rollback_error:

                            rollback_errors.append(
                                f"Original-file rollback failed: {rollback_error}"
                            )

                    failed_uploads += 1

                    error_message = (
                        f"Failed to process {filename}: {upload_error}"
                    )

                    if rollback_errors:

                        error_message += (
                            " | " + " | ".join(rollback_errors)
                        )

                    st.sidebar.error(error_message)

                    continue

                # Step 4: Remove older GridFS originals only
                # after the new upload and chunk commit succeed.
                cleanup_warning = None

                try:

                    delete_original_document(
                        filename,
                        exclude_file_id=original_file_id,
                    )

                except Exception as cleanup_error:

                    cleanup_warning = str(cleanup_error)

                # Mark upload as successfully processed.
                st.session_state.processed_files.add(filename)

                st.session_state.removed_files.discard(filename)

                successful_uploads += 1

                if cleanup_warning:

                    st.sidebar.warning(
                        f"{filename} uploaded successfully, but cleanup "
                        f"of an older original file failed: {cleanup_warning}"
                    )

                else:

                    st.sidebar.success(
                        f"{filename} uploaded successfully!"
                    )

            # Upload summary.
            if successful_uploads:

                st.sidebar.success(
                    f"{successful_uploads} file(s) uploaded successfully."
                )

            if failed_uploads:

                st.sidebar.error(
                    f"{failed_uploads} file(s) failed to upload."
                )

    # ========================================================
    # DOCUMENT MANAGER
    # ========================================================

    st.sidebar.subheader("📂 Your Documents")

    current_documents = list_documents()

    if current_documents:

        for i, doc in enumerate(current_documents):

            ext = doc.split(".")[-1].upper()

            st.sidebar.write(f"📄 {doc}")

            st.sidebar.caption(f"{ext} document")

            remove_key = f"remove_{i}_{doc}"

            if st.sidebar.button(
                "🗑️ Remove",
                key=remove_key,
                use_container_width=True,
            ):

                try:

                    deletion_result = remove_document(doc)

                    st.session_state.removed_files.add(doc)

                    st.session_state.processed_files.discard(doc)

                    st.session_state.uploader_key += 1

                    st.sidebar.success(
                        f"{doc} removed successfully. "
                        f"{deletion_result['deleted_chunks']} chunk(s) "
                        f"and {deletion_result['deleted_originals']} "
                        f"original file(s) deleted."
                    )

                    st.rerun()

                except Exception as deletion_error:

                    st.sidebar.error(
                        f"Failed to remove {doc}: {deletion_error}"
                    )

    else:

        st.sidebar.info(
            "No documents uploaded yet."
        )

    # ========================================================
    # EXPORT DOCUMENT LIST
    # ========================================================

    if st.sidebar.button("📑 Export Document List"):

        doc_list = "\n".join(list_documents())

        st.sidebar.download_button(
            "Download Docs",
            doc_list,
            "documents_list.txt",
            mime="text/plain",
        )

    # ========================================================
    # CHAT DISPLAY
    # ========================================================

    st.header("Chat 💬")

    chat_display = st.container()

    with chat_display:

        for chat in st.session_state.history:

            if "user" in chat:

                render_chat_message(
                    chat["user"],
                    "user",
                )

            elif "bot" in chat:

                render_chat_message(
                    chat["bot"],
                    "bot",
                )

    # ========================================================
    # CHAT INPUT
    # ========================================================

    user_query = st.chat_input(
        "Ask something about your documents..."
    )

    if user_query:

        with chat_display:

            render_chat_message(
                user_query,
                "user",
            )

            with st.spinner("Chatbot is typing..."):

                retrieved_docs = retrieve_relevant_documents(
                    user_query
                )

                bot_response = generate_response(
                    user_query,
                    retrieved_docs,
                    st.session_state.history + [
                        {"user": user_query}
                    ],
                )

        # Save to MongoDB first.
        # If saving fails, don't update visible history.
        save_chat(
            user_query,
            bot_response,
        )

        # Update main chat after successful persistence.
        st.session_state.history.extend([
            {"user": user_query},
            {"bot": bot_response},
        ])

        st.rerun()

    # ========================================================
    # SEARCH CHAT HISTORY
    # ========================================================

    search_term = st.sidebar.text_input(
        "🔎 Search Chat History"
    )

    if search_term:

        for i, chat in enumerate(
            st.session_state.chat_history
        ):

            if (
                search_term.lower() in chat["query"].lower()
                or search_term.lower() in chat["answer"].lower()
            ):

                safe_query = html.escape(
                    str(chat["query"]),
                    quote=True,
                )

                st.sidebar.markdown(
                    f"**Q{i + 1}: {safe_query}**"
                )

                # Display answer as plain text.
                st.sidebar.text(
                    str(chat["answer"])
                )

    # ========================================================
    # EXPORT CHAT
    # ========================================================

    if st.sidebar.button("📑 Export Chat"):

        exported_text = export_chat()

        if exported_text:

            st.sidebar.download_button(
                "Download Chat",
                exported_text,
                "chat_history.txt",
                mime="text/plain",
            )

        else:

            st.sidebar.info(
                "No chat history to export."
            )


    # ========================================================
    # CLEAR CHAT HISTORY
    # ========================================================

    st.divider()

    if st.button("🗑️ Clear Chat"):

        try:
            clear_chat_history()

            st.success("Chat history cleared successfully!")

            st.rerun()

        except Exception as clear_error:

            st.error(
                f"Failed to clear chat history: {clear_error}"
            )


# ============================================================
# APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
