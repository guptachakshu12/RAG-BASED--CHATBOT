
import io
import os
import re
import uuid
from functools import lru_cache

import docx
import pandas as pd
import pdfplumber

from gridfs import GridFSBucket
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

LOGICAL_CHUNK_SIZE = 1000
LOGICAL_CHUNK_OVERLAP = 100

EMBEDDING_CHUNK_SIZE = 220
EMBEDDING_CHUNK_OVERLAP = 40

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EXPECTED_EMBEDDING_DIMENSION = 384

MONGODB_DEFAULT_DATABASE = "rag_db"
MONGODB_DEFAULT_COLLECTION = "document_chunks"
MONGODB_DEFAULT_GRIDFS_BUCKET = "original_documents"
MONGODB_DEFAULT_VECTOR_INDEX = "document_vector_index"


# ============================================================
# CUSTOM EXCEPTION
# ============================================================

class DocumentBatchInsertError(RuntimeError):
    """Raised when insertion and rollback both fail."""

    def __init__(self, batch_id, original_error, rollback_error):
        self.batch_id = batch_id
        self.original_error = original_error
        self.rollback_error = rollback_error

        super().__init__(
            f"Chunk insertion failed: {original_error}. "
            f"Initial rollback failed: {rollback_error}. "
            f"Batch ID: {batch_id}"
        )


# ============================================================
# EMBEDDING MODEL
# ============================================================

model = SentenceTransformer(EMBEDDING_MODEL_NAME)


# ============================================================
# MONGODB CONNECTION
# ============================================================

@lru_cache(maxsize=1)
def _get_mongo_client(uri):
    return MongoClient(
        uri,
        serverSelectionTimeoutMS=5000
    )


def get_document_collection():

    uri = os.getenv("MONGODB_URI")

    if not uri:
        raise RuntimeError(
            "MONGODB_URI is not set in the environment."
        )

    database_name = os.getenv(
        "MONGODB_DATABASE",
        MONGODB_DEFAULT_DATABASE
    )

    collection_name = os.getenv(
        "MONGODB_COLLECTION",
        MONGODB_DEFAULT_COLLECTION
    )

    return _get_mongo_client(uri)[
        database_name
    ][collection_name]


def get_document_database():
    return get_document_collection().database


# ============================================================
# GRIDFS - ORIGINAL DOCUMENT STORAGE
# ============================================================

def get_gridfs_bucket():

    database = get_document_database()

    bucket_name = os.getenv(
        "MONGODB_GRIDFS_BUCKET",
        MONGODB_DEFAULT_GRIDFS_BUCKET
    )

    return GridFSBucket(
        database,
        bucket_name=bucket_name
    )


def delete_original_document(
    filename,
    exclude_file_id=None
):

    if not isinstance(filename, str) or not filename.strip():
        raise ValueError(
            "Document filename cannot be empty."
        )

    bucket = get_gridfs_bucket()

    bucket_name = os.getenv(
        "MONGODB_GRIDFS_BUCKET",
        MONGODB_DEFAULT_GRIDFS_BUCKET
    )

    files_collection = get_document_database()[
        f"{bucket_name}.files"
    ]

    query = {
        "metadata.original_filename": filename
    }

    if exclude_file_id is not None:
        query["_id"] = {
            "$ne": exclude_file_id
        }

    existing_files = files_collection.find(
        query,
        {"_id": 1}
    )

    deleted_count = 0

    for file_record in existing_files:

        bucket.delete(file_record["_id"])
        deleted_count += 1

    return deleted_count


def delete_original_document_by_id(file_id):

    if file_id is None:
        raise ValueError(
            "GridFS file ID cannot be empty."
        )

    get_gridfs_bucket().delete(file_id)


def save_original_document(
    file_bytes,
    filename,
    replace_existing=True
):

    if not file_bytes:
        raise ValueError(
            "Cannot save an empty document."
        )

    if not isinstance(filename, str) or not filename.strip():
        raise ValueError(
            "Document filename cannot be empty."
        )

    bucket = get_gridfs_bucket()

    new_file_id = bucket.upload_from_stream(
        filename,
        io.BytesIO(file_bytes),
        metadata={
            "original_filename": filename
        }
    )

    if replace_existing:

        try:

            delete_original_document(
                filename,
                exclude_file_id=new_file_id
            )

        except Exception:

            try:

                delete_original_document_by_id(
                    new_file_id
                )

            except Exception as cleanup_error:

                raise RuntimeError(
                    "GridFS replacement failed and the new "
                    "original file could not be rolled back."
                ) from cleanup_error

            raise

    return new_file_id


# ============================================================
# DOCUMENT EXTRACTION
# ============================================================

def load_txt(file_path):

    if hasattr(file_path, "read"):

        content = file_path.read()

        if isinstance(content, bytes):
            content = content.decode("utf-8-sig")

        return [
            line.strip()
            for line in content.splitlines()
            if line.strip()
        ]

    with open(
        file_path,
        "r",
        encoding="utf-8-sig"
    ) as file:

        return [
            line.strip()
            for line in file.readlines()
            if line.strip()
        ]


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


# ============================================================
# CHUNK SETTINGS VALIDATION
# ============================================================

def _validate_chunk_settings(
    chunk_size,
    overlap
):

    if (
        not isinstance(chunk_size, int)
        or isinstance(chunk_size, bool)
        or chunk_size <= 0
    ):

        raise ValueError(
            "chunk_size must be a positive integer."
        )

    if (
        not isinstance(overlap, int)
        or isinstance(overlap, bool)
        or overlap < 0
        or overlap >= chunk_size
    ):

        raise ValueError(
            "overlap must be non-negative and "
            "smaller than chunk_size."
        )


# ============================================================
# LOGICAL WORD-BASED CHUNKING
# ============================================================

def chunk_text(
    text,
    chunk_size=LOGICAL_CHUNK_SIZE,
    overlap=LOGICAL_CHUNK_OVERLAP
):
    """
    Split text into configurable overlapping word chunks.

    Defaults:
        1000 words per chunk
        100 words overlap
        900-word step size

    These chunks preserve parent document context.
    """

    if not isinstance(text, str):
        raise TypeError(
            "Input text must be a string."
        )

    _validate_chunk_settings(
        chunk_size,
        overlap
    )

    if not text.strip():
        return []

    words = re.findall(r"\S+", text)

    if not words:
        return []

    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(words), step):

        chunk_words = words[
            start:start + chunk_size
        ]

        if not chunk_words:
            break

        chunks.append(
            " ".join(chunk_words)
        )

        if start + chunk_size >= len(words):
            break

    return chunks


# ============================================================
# TOKEN-SAFE EMBEDDING SEGMENTATION
# ============================================================

def split_into_embedding_segments(
    logical_chunk,
    chunk_size=EMBEDDING_CHUNK_SIZE,
    overlap=EMBEDDING_CHUNK_OVERLAP
):
    """
    Split a logical chunk into model-safe token segments.

    The actual segment size never exceeds the model's
    available input-token limit after special tokens.
    """

    if not isinstance(logical_chunk, str):
        raise TypeError(
            "Logical chunk must be a string."
        )

    _validate_chunk_settings(
        chunk_size,
        overlap
    )

    if not logical_chunk.strip():
        return []

    tokenizer = model[0].tokenizer

    special_tokens = (
        tokenizer.num_special_tokens_to_add(
            pair=False
        )
    )

    model_limit = model.max_seq_length

    effective_model_limit = (
        model_limit - special_tokens
    )

    if effective_model_limit <= 0:
        raise RuntimeError(
            "Invalid embedding model token limit."
        )

    effective_chunk_size = min(
        chunk_size,
        effective_model_limit
    )

    effective_overlap = min(
        overlap,
        effective_chunk_size - 1
    )

    token_ids = tokenizer.encode(
        logical_chunk,
        add_special_tokens=False
    )

    if not token_ids:
        return []

    segments = []

    step = (
        effective_chunk_size - effective_overlap
    )

    for start in range(0, len(token_ids), step):

        segment_tokens = token_ids[
            start:start + effective_chunk_size
        ]

        if not segment_tokens:
            break

        segment = tokenizer.decode(
            segment_tokens,
            skip_special_tokens=True
        ).strip()

        if segment:
            segments.append(segment)

        if (
            start + effective_chunk_size
            >= len(token_ids)
        ):
            break

    return segments


# ============================================================
# LOAD DOCUMENTS AND INSERT A NEW BATCH
# ============================================================

def load_documents(
    file_path=None,
    document_name=None,
    file_bytes=None,
    logical_chunk_size=LOGICAL_CHUNK_SIZE,
    logical_chunk_overlap=LOGICAL_CHUNK_OVERLAP,
    embedding_chunk_size=EMBEDDING_CHUNK_SIZE,
    embedding_chunk_overlap=EMBEDDING_CHUNK_OVERLAP
):
    """
    Document processing pipeline:

    1. Extract document text.
    2. Create configurable word-based logical chunks.
    3. Create model-safe token embedding segments.
    4. Generate 384-dimensional embeddings.
    5. Insert all segments as a staged MongoDB batch.

    Each embedding segment stores its complete parent chunk.

    Existing callers remain compatible because all new
    configuration parameters have defaults.
    """

    # --------------------------------------------------------
    # VALIDATE CONFIGURATION
    # --------------------------------------------------------

    _validate_chunk_settings(
        logical_chunk_size,
        logical_chunk_overlap
    )

    _validate_chunk_settings(
        embedding_chunk_size,
        embedding_chunk_overlap
    )

    # --------------------------------------------------------
    # GET DOCUMENT SOURCE
    # --------------------------------------------------------

    if file_bytes is not None:

        if (
            not isinstance(file_bytes, bytes)
            or not file_bytes
        ):

            raise ValueError(
                "Invalid or empty document bytes."
            )

        filename = (
            document_name or "uploaded_document"
        )

        document_source = io.BytesIO(file_bytes)

    else:

        if not file_path:
            raise ValueError(
                "Either file_path or file_bytes "
                "must be provided."
            )

        filename = (
            document_name
            or os.path.basename(file_path)
        )

        document_source = file_path

    if (
        not isinstance(filename, str)
        or not filename.strip()
    ):

        raise ValueError(
            "Document filename cannot be empty."
        )

    extension = os.path.splitext(filename)[-1].lower()

    loaders = {
        ".txt": load_txt,
        ".pdf": load_pdf,
        ".docx": load_docx,
        ".xlsx": load_xlsx,
    }

    loader = loaders.get(extension)

    if loader is None:
        raise ValueError(
            f"Unsupported file type: {extension}"
        )

    # --------------------------------------------------------
    # EXTRACT DOCUMENT TEXT
    # --------------------------------------------------------

    raw_document = loader(
        document_source
    )

    full_text = " ".join(raw_document)

    if not full_text.strip():
        raise ValueError(
            f"No readable text found in {filename}."
        )

    # --------------------------------------------------------
    # CREATE LOGICAL WORD-BASED CHUNKS
    # --------------------------------------------------------

    logical_chunks = chunk_text(
        full_text,
        chunk_size=logical_chunk_size,
        overlap=logical_chunk_overlap
    )

    if not logical_chunks:
        raise ValueError(
            f"No readable text found in {filename}."
        )

    # --------------------------------------------------------
    # CREATE EMBEDDING SEGMENTS
    # --------------------------------------------------------

    records = []

    chunk_index = 0

    for parent_chunk_index, parent_text in enumerate(
        logical_chunks
    ):

        parent_chunk_id = str(uuid.uuid4())

        embedding_segments = split_into_embedding_segments(
            parent_text,
            chunk_size=embedding_chunk_size,
            overlap=embedding_chunk_overlap
        )

        for segment_index, segment in enumerate(
            embedding_segments
        ):

            records.append({

                "filename": filename,

                # Global embedding segment index.
                "chunk_index": chunk_index,

                # Parent logical chunk information.
                "parent_chunk_id": parent_chunk_id,
                "parent_chunk_index": parent_chunk_index,
                "parent_text": parent_text,

                # Individual embedding segment information.
                "segment_index": segment_index,
                "text": segment,

                # Batch ID and embedding are added below.
            })

            chunk_index += 1

    if not records:
        raise ValueError(
            "No embedding segments were generated."
        )

    # --------------------------------------------------------
    # GENERATE EMBEDDINGS BEFORE DATABASE MODIFICATION
    # --------------------------------------------------------

    embedding_texts = [
        record["text"]
        for record in records
    ]

    embeddings = model.encode(
        embedding_texts,
        show_progress_bar=False,
        convert_to_numpy=True
    )

    if len(embeddings) != len(records):
        raise RuntimeError(
            "Embedding count does not match segment count."
        )

    expected_dimension = (
        model.get_sentence_embedding_dimension()
    )

    if expected_dimension != EXPECTED_EMBEDDING_DIMENSION:
        raise RuntimeError(
            f"Unexpected embedding dimension: "
            f"{expected_dimension}. "
            f"Expected {EXPECTED_EMBEDDING_DIMENSION}."
        )

    batch_id = str(uuid.uuid4())

    for record, embedding in zip(records, embeddings):

        if len(embedding) != expected_dimension:
            raise RuntimeError(
                "An embedding has an unexpected dimension."
            )

        record["embedding"] = embedding.tolist()
        record["batch_id"] = batch_id

    # --------------------------------------------------------
    # INSERT NEW BATCH
    # --------------------------------------------------------

    collection = get_document_collection()

    try:

        result = collection.insert_many(
            records,
            ordered=True
        )

        if len(result.inserted_ids) != len(records):
            raise RuntimeError(
                "Not all document chunks were inserted."
            )

    except Exception as insertion_error:

        try:

            collection.delete_many({
                "batch_id": batch_id
            })

        except Exception as rollback_error:

            raise DocumentBatchInsertError(
                batch_id=batch_id,
                original_error=insertion_error,
                rollback_error=rollback_error
            ) from insertion_error

        raise

    # --------------------------------------------------------
    # RETURN BATCH INFORMATION
    # --------------------------------------------------------

    return {
        "filename": filename,
        "logical_chunks": len(logical_chunks),
        "chunks_inserted": len(records),
        "batch_id": batch_id,

        "chunk_size_words": logical_chunk_size,
        "chunk_overlap_words": logical_chunk_overlap,

        "embedding_segment_size": embedding_chunk_size,
        "embedding_segment_overlap": embedding_chunk_overlap,

        "embedding_dimension": expected_dimension,
    }


# ============================================================
# TRANSACTION-SAFE DOCUMENT BATCH COMMIT
# ============================================================

def commit_document_batch(
    filename,
    batch_id
):
    """
    Commit the newly inserted batch.

    Deletes older chunks for the same filename inside
    a MongoDB transaction.

    If deletion fails, the transaction is aborted.
    """

    if not isinstance(filename, str) or not filename.strip():
        raise ValueError(
            "Document filename cannot be empty."
        )

    if not isinstance(batch_id, str) or not batch_id.strip():
        raise ValueError(
            "Batch ID cannot be empty."
        )

    collection = get_document_collection()

    client = collection.database.client

    with client.start_session() as session:

        with session.start_transaction():

            new_batch_count = collection.count_documents(
                {
                    "filename": filename,
                    "batch_id": batch_id
                },
                session=session
            )

            if new_batch_count == 0:
                raise RuntimeError(
                    "Cannot commit: the new document batch "
                    "does not exist."
                )

            result = collection.delete_many(
                {
                    "filename": filename,
                    "batch_id": {
                        "$ne": batch_id
                    }
                },
                session=session
            )

            deleted_count = result.deleted_count

    return deleted_count


# ============================================================
# ROLLBACK A NEW DOCUMENT BATCH
# ============================================================

def delete_document_chunks_by_batch(batch_id):

    if not isinstance(batch_id, str) or not batch_id.strip():
        raise ValueError(
            "Batch ID cannot be empty."
        )

    result = get_document_collection().delete_many({
        "batch_id": batch_id
    })

    return result.deleted_count


# ============================================================
# DELETE ALL CHUNKS FOR A DOCUMENT
# ============================================================

def delete_document_chunks(filename):

    if not isinstance(filename, str) or not filename.strip():
        raise ValueError(
            "Document filename cannot be empty."
        )

    result = get_document_collection().delete_many({
        "filename": filename
    })

    return result.deleted_count


# ============================================================
# LIST DOCUMENTS
# ============================================================

def list_document_names():

    return sorted(
        get_document_collection().distinct(
            "filename"
        )
    )


# ============================================================
# VECTOR SEARCH / RETRIEVAL
# ============================================================

def retrieve_relevant_documents(
    query,
    top_k=5
):
    """
    Retrieve relevant logical chunks using Atlas Vector Search.

    Searches individual embedding segments, then returns
    complete parent logical chunks.

    Backward compatible:
        Returns list[str]

    Supports:
        New documents with parent_text.
        Legacy documents with only text.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError(
            "Search query cannot be empty."
        )

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k <= 0
    ):

        raise ValueError(
            "top_k must be a positive integer."
        )

    query = query.strip()

    # --------------------------------------------------------
    # GENERATE QUERY EMBEDDING
    # --------------------------------------------------------

    query_embedding = model.encode(
        [query],
        show_progress_bar=False,
        convert_to_numpy=True
    )[0].tolist()

    if len(query_embedding) != EXPECTED_EMBEDDING_DIMENSION:
        raise RuntimeError(
            "Query embedding has an unexpected dimension."
        )

    collection = get_document_collection()

    # --------------------------------------------------------
    # RETRIEVAL LIMITS
    # --------------------------------------------------------

    retrieval_limit = max(
        top_k * 10,
        50
    )

    candidate_limit = max(
        retrieval_limit * 10,
        500
    )

    # --------------------------------------------------------
    # MONGODB ATLAS VECTOR SEARCH
    # --------------------------------------------------------

    results = list(
        collection.aggregate([

            {
                "$vectorSearch": {

                    "index": os.getenv(
                        "MONGODB_VECTOR_INDEX",
                        MONGODB_DEFAULT_VECTOR_INDEX
                    ),

                    "path": "embedding",

                    "queryVector": query_embedding,

                    "numCandidates": candidate_limit,

                    "limit": retrieval_limit,
                }
            },

            {
                "$project": {

                    "_id": 1,
                    "filename": 1,
                    "chunk_index": 1,

                    "parent_chunk_id": 1,
                    "parent_chunk_index": 1,

                    "segment_index": 1,

                    "text": 1,
                    "parent_text": 1,

                    "score": {
                        "$meta": "vectorSearchScore"
                    }
                }
            }

        ])
    )

    # --------------------------------------------------------
    # DEDUPLICATE PARENT CHUNKS
    # --------------------------------------------------------

    retrieved_parents = {}

    for result in results:

        # New documents use parent_chunk_id.
        # Legacy documents fall back to MongoDB document ID.

        parent_id = result.get("parent_chunk_id")

        if parent_id is None:
            parent_id = result.get("_id")

        if parent_id is None:
            continue

        # Return complete parent context when available.
        # Legacy records fall back to their segment text.

        parent_text = (
            result.get("parent_text")
            or result.get("text")
        )

        if not parent_text:
            continue

        score = result.get("score", 0)

        if parent_id not in retrieved_parents:

            retrieved_parents[parent_id] = {

                "filename": result.get("filename"),

                "parent_chunk_index": result.get(
                    "parent_chunk_index",
                    result.get("chunk_index")
                ),

                "text": parent_text,

                "score": score,
            }

        elif score > retrieved_parents[parent_id]["score"]:

            retrieved_parents[parent_id]["score"] = score

    # --------------------------------------------------------
    # SORT AND LIMIT UNIQUE LOGICAL CHUNKS
    # --------------------------------------------------------

    ranked_parents = sorted(
        retrieved_parents.values(),
        key=lambda item: item["score"],
        reverse=True
    )

    ranked_parents = ranked_parents[:top_k]

    # --------------------------------------------------------
    # DEBUG INFORMATION
    # --------------------------------------------------------

    print(
        "\n========== ATLAS RETRIEVAL RESULTS =========="
    )

    print("Question:", query)

    print(
        "Retrieved embedding segments:",
        len(results)
    )

    print(
        "Unique logical chunks:",
        len(ranked_parents)
    )

    for result in ranked_parents:

        print(
            "\nLogical chunk:",
            result["parent_chunk_index"]
        )

        print(
            "Filename:",
            result["filename"]
        )

        print(
            "Similarity score:",
            result["score"]
        )

        print(
            "Retrieved text:",
            result["text"][:500],
            "..."
        )

        print("---------------------------------------------")

    # --------------------------------------------------------
    # BACKWARD-COMPATIBLE RETURN
    # --------------------------------------------------------

    return [
        result["text"]
        for result in ranked_parents
    ]
