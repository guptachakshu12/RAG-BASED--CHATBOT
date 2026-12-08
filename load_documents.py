import os
from functools import lru_cache

import docx
import pandas as pd
import pdfplumber
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer


model = SentenceTransformer("all-MiniLM-L6-v2")


@lru_cache(maxsize=1)
def _get_mongo_client(uri):
    return MongoClient(uri, serverSelectionTimeoutMS=5000)


def get_document_collection():
    uri = os.getenv("MONGODB_URI")
    if not uri:
        raise RuntimeError("MONGODB_URI is not set in the environment.")

    database_name = os.getenv("MONGODB_DATABASE", "rag_db")
    collection_name = os.getenv("MONGODB_COLLECTION", "document_chunks")
    return _get_mongo_client(uri)[database_name][collection_name]


def load_txt(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        return [line.strip() for line in file.readlines() if line.strip()]


def load_pdf(file_path):
    pdf_text = []
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                pdf_text.append(text.strip())
    return pdf_text


def load_docx(file_path):
    document = docx.Document(file_path)
    return [
        paragraph.text.strip()
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    ]


def load_xlsx(file_path):
    excel_text = []
    dataframe = pd.read_excel(file_path)
    for column in dataframe.columns:
        excel_text.extend(
            str(cell).strip()
            for cell in dataframe[column]
            if pd.notnull(cell)
        )
    return excel_text


def chunk_text(text, chunk_size=300, overlap=50):
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size.")

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def load_documents(file_path, document_name=None):
    extension = os.path.splitext(file_path)[-1].lower()
    loaders = {
        ".txt": load_txt,
        ".pdf": load_pdf,
        ".docx": load_docx,
        ".xlsx": load_xlsx,
    }

    loader = loaders.get(extension)
    if loader is None:
        raise ValueError(f"Unsupported file type: {extension}")

    raw_document = loader(file_path)
    full_text = " ".join(raw_document)
    chunks = chunk_text(full_text)
    if not chunks:
        raise ValueError(f"No readable text found in {document_name or file_path}.")

    embeddings = model.encode(chunks)
    filename = document_name or os.path.basename(file_path)
    records = [
        {
            "filename": filename,
            "chunk_index": chunk_index,
            "text": chunk,
            "embedding": embedding.tolist(),
        }
        for chunk_index, (chunk, embedding) in enumerate(zip(chunks, embeddings))
    ]

    collection = get_document_collection()
    collection.delete_many({"filename": filename})
    collection.insert_many(records)
    return len(records)


def delete_document_chunks(filename):
    get_document_collection().delete_many({"filename": filename})


def list_document_names():
    return get_document_collection().distinct("filename")


def retrieve_relevant_documents(query, top_k=5):
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    query_embedding = model.encode([query])[0].tolist()
    collection = get_document_collection()
    results = collection.aggregate(
        [
            {
                "$vectorSearch": {
                    "index": os.getenv(
                        "MONGODB_VECTOR_INDEX", "document_vector_index"
                    ),
                    "path": "embedding",
                    "queryVector": query_embedding,
                    "numCandidates": max(top_k * 10, 50),
                    "limit": top_k,
                }
            },
            {"$project": {"_id": 0, "text": 1}},
        ]
    )
    return [result["text"] for result in results]
