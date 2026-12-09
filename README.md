# 🧠 RAG-Based Document QA Chatbot

A Retrieval-Augmented Generation (RAG) application that allows users to upload documents and ask questions using natural language. The application retrieves relevant document content using semantic vector search and generates context-aware answers using Google Gemini.

Built with Python, Streamlit, MongoDB Atlas Vector Search, GridFS, and Sentence Transformers.

## 🚀 Features

- 📄 **Multi-format Document Upload:** Upload PDF, DOCX, TXT, and XLSX documents.
- 🔍 **Semantic Search:** Retrieve relevant document chunks using vector embeddings.
- 🧠 **Retrieval-Augmented Generation:** Generate answers grounded in retrieved document context.
- 🤖 **Google Gemini Integration:** Use Gemini for context-aware answer generation.
- 🗄️ **MongoDB Atlas Integration:** Store document chunks and metadata in MongoDB.
- 📦 **GridFS Storage:** Store original uploaded documents.
- 💬 **Chat History:** Persist and retrieve previous conversations.
- 🗂️ **Document Management:** View and remove uploaded documents.
- 🔐 **Environment-Based Configuration:** Keep API keys and database credentials outside the source code.



## 🚀 Screenshots

## 1. Application Interface
<img width="1917" height="916" alt="Screenshot 2026-12-09 131314" src="https://github.com/user-attachments/assets/adef9800-a4e4-40a1-beaa-b29c1693307c" />

## 2. MongoDB Interface
<img width="1238" height="537" alt="Screenshot 2026-12-09 131553" src="https://github.com/user-attachments/assets/83716a78-6a54-42a2-a9e2-92710612a4f1" />

## 3. Document files
<img width="1917" height="926" alt="Screenshot 2026-12-09 131636" src="https://github.com/user-attachments/assets/9d762e07-dbe6-4131-80ad-367449bf1598" />

## 4.Chat History
<img width="1917" height="921" alt="Screenshot 2026-12-09 131703" src="https://github.com/user-attachments/assets/533f9451-5cc0-4e4c-9872-8ea09125213a" />

## 5.Chunks Returned Example
<img width="1517" height="883" alt="Screenshot 2026-12-09 133032" src="https://github.com/user-attachments/assets/a577fcb9-fec5-4662-8578-a7a13d69b541" />


## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| LLM | Google Gemini API |
| Embedding Model | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector Database | MongoDB Atlas Vector Search |
| Document Storage | MongoDB GridFS |
| Database | MongoDB Atlas |
| Document Parsing | PyPDF / PDFPlumber, python-docx, Pandas |
| Environment Configuration | python-dotenv |

## 🏗️ System Architecture

```text
             DOCUMENT UPLOAD
                    |
                    v
            DOCUMENT PARSING
                    |
                    v
              TEXT CHUNKING
                    |
                    v
           EMBEDDING GENERATION
          (Sentence Transformers)
                    |
                    v
          MONGODB ATLAS STORAGE
                    |
              +-----+------+
              |            |
              v            v
        Document Chunks   Original Files
              |            |
              v            v
        Vector Search      GridFS
              |
              v
          USER QUESTION
              |
              v
       QUERY EMBEDDING
              |
              v
       ATLAS VECTOR SEARCH
              |
              v
       RELEVANT CHUNKS
              |
              v
       GOOGLE GEMINI API
              |
              v
       CONTEXT-AWARE ANSWER
              |
              v
          STREAMLIT UI
```

## 📂 Project Structure

```text
RAG-Based-Document-QA-ChatBot/
│
├── app.py                  # Main Streamlit application
├── load_documents.py       # Document parsing, chunking,
│                           # embeddings and vector retrieval
├── gemini.py               # Gemini API integration
├── chat_history.py         # Chat history management
├── document_manager.py     # Uploaded document management
├── utils.py                # Environment and utility functions
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
├── .gitignore              # Ignored files and secrets
└── README.md               # Project documentation
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/guptachakshu12/RAG-BASED--CHATBOT.git

cd RAG-BASED--CHATBOT
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root directory.

You can use `.env.example` as a template:

```bash
MONGODB_DATABASE=your_database_name
MONGODB_URI=your_mongodb_connection_string
GEMINI_API_KEY=your_gemini_api_key
```

Replace the placeholder values with your own credentials.

**Important:** Never upload your actual `.env` file or expose API keys and database credentials on GitHub.

### 5. Configure MongoDB Atlas

1. Create a MongoDB Atlas cluster.
2. Configure database access credentials.
3. Allow your application's IP address in Network Access.
4. Create the database specified by `MONGODB_DATABASE`.
5. Configure an Atlas Vector Search index on the document chunks collection.

The vector search index must match the embedding dimensions and field names used in the application.

**Note:** The MongoDB database, collection names, GridFS bucket, and vector index configuration must match the application's implementation.

### 6. Configure Google Gemini

1. Obtain a Gemini API key from Google AI Studio.
2. Add the key to your `.env` file as `GEMINI_API_KEY`.
3. Ensure the configured Gemini model is available to your API key.

### 7. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser, typically at:

```text
http://localhost:8501
```

## 🔄 How It Works

### Document Ingestion

1. Users upload supported documents through the Streamlit interface.
2. The application extracts text from uploaded files.
3. Extracted content is divided into smaller chunks.
4. Sentence Transformers generates vector embeddings for each chunk.
5. Document chunks, embeddings, and associated metadata are stored in MongoDB Atlas.
6. Original uploaded documents are stored using MongoDB GridFS.

### Question Answering

1. Users submit a natural language question.
2. The question is converted into an embedding.
3. MongoDB Atlas Vector Search retrieves semantically relevant document chunks.
4. Retrieved context is passed to Google Gemini.
5. Gemini generates a context-aware response based on the retrieved information.
6. The conversation is saved in MongoDB for chat history.

### Document Management

- View uploaded documents.
- Remove uploaded documents.
- Delete associated document chunks and original files from storage.

## 📄 Supported Document Formats

| Format | Extension |
|---|---|
| PDF | `.pdf` |
| Microsoft Word | `.docx` |
| Text | `.txt` |
| Microsoft Excel | `.xlsx` |

## 🔐 Security

- API keys and database credentials are managed through environment variables.
- Actual `.env` files are excluded from version control.
- `.env.example` provides a safe configuration template.
- MongoDB access should be configured with appropriate database permissions and network restrictions.

## 💡 Use Cases

- 📚 Academic research and document analysis.
- 📑 Searching information in business documents.
- 🏢 Internal company knowledge management.
- 📋 Question answering over uploaded reports.
- 📖 Searching and understanding large document collections.

## 🔮 Future Improvements

- Display retrieved source chunks and document references in the UI.
- Improve chunking strategies and retrieval quality.
- Add user authentication and role-based access.
- Support additional document formats.
- Add document-level filtering and advanced search.
- Improve response evaluation and retrieval accuracy.

## 👨‍💻 Author

**Chakshu Gupta**

B.Tech – Artificial Intelligence and Machine Learning

Software Developer | AI & Full-Stack Developer

- GitHub: https://github.com/guptachakshu12
- LinkedIn: https://linkedin.com/in/guptachakshu1

