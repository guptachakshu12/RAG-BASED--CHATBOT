
from load_documents import (
    delete_document_chunks,
    delete_original_document,
    list_document_names,
)


def list_documents():
    return sorted(list_document_names())


def remove_document(doc_name):

    if not isinstance(doc_name, str) or not doc_name.strip():
        raise ValueError("Document name cannot be empty.")

    doc_name = doc_name.strip()

    # Step 1: Delete extracted chunks and embeddings.
    try:

        deleted_chunks = delete_document_chunks(doc_name)

    except Exception as deletion_error:

        raise RuntimeError(
            f"Failed to delete chunks for '{doc_name}'. "
            "Original documents were preserved."
        ) from deletion_error

    # Step 2: Delete original documents from GridFS.
    try:

        deleted_originals = delete_original_document(doc_name)

    except Exception as deletion_error:

        raise RuntimeError(
            f"Chunks for '{doc_name}' were deleted, "
            "but original document deletion failed. "
            "Please check MongoDB GridFS."
        ) from deletion_error

    return {
        "filename": doc_name,
        "deleted_chunks": deleted_chunks,
        "deleted_originals": deleted_originals,
    }
