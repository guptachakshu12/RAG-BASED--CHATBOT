from load_documents import delete_document_chunks, list_document_names


def list_documents():
    return sorted(list_document_names())


def remove_document(doc_name):
    delete_document_chunks(doc_name)