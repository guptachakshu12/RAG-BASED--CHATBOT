
from load_documents import (
    delete_document_chunks,
    delete_original_document,
    list_document_names,
)

def list_documents():
    return sorted(list_document_names())


def remove_document(doc_name):

    # Delete extracted chunks and embeddings from MongoDB
    delete_document_chunks(doc_name)

    # Delete original uploaded file from MongoDB GridFS
    delete_original_document(doc_name)
