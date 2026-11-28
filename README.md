# Knowledge Assistant RAG

A Python-based Retrieval-Augmented Generation (RAG) application that enables users to ask questions and retrieve relevant information from PDF documents using semantic search and Large Language Models (LLMs).

The application uses LangChain for document processing, Hugging Face embeddings for text representation, ChromaDB for vector storage, and Groq API for AI-powered answer generation.

## Features

- **PDF Document Loading:** Extracts text and metadata from PDF documents using PyPDF.
- **Text Splitting:** Divides extracted content into smaller, manageable chunks using Recursive Character Text Splitter.
- **Text Embeddings:** Converts text into numerical vector representations using the Hugging Face Sentence Transformer model.
- **Vector Database:** Stores and retrieves document embeddings using ChromaDB.
- **Semantic Search:** Retrieves the four most relevant document chunks based on user queries.
- **AI-Powered Answers:** Uses Groq API with the GPT-OSS-20B model to generate answers from retrieved context.
- **Source References:** Includes source references in generated answers.
- **Persistent Storage:** Saves document embeddings locally to avoid repeating PDF indexing every time the application runs.
- **Unique Document IDs:** Uses SHA-256 hashing to generate unique document identifiers.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.12 | Core programming language |
| LangChain | Document processing and retrieval |
| PyPDF | PDF text extraction |
| Hugging Face | Text embedding generation |
| Sentence Transformers | Embedding model |
| ChromaDB | Vector database |
| Groq API | LLM-powered response generation |
| OpenAI Python SDK | Groq API integration |
| UV | Python package and environment management |
| Tiktoken | Token-based text splitting |

## Embedding Model

The project uses:

`sentence-transformers/all-MiniLM-L6-v2`

## LLM Model

The project uses:

`openai/gpt-oss-20b`

Through the Groq API using an OpenAI-compatible client.

## Project Structure

```text
Knowledge-Assistant-RAG/
│
├── chat.py              # Main RAG application
├── Python.pdf           # Input PDF document (local file)
├── pyproject.toml       # Project configuration and dependencies
├── uv.lock              # Dependency lock file
├── .python-version      # Python version configuration
├── .gitignore           # Git ignored files
├── .env                 # API keys (not uploaded)
│
└── chroma/              # Persistent vector database (local)
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/mysstudy194/knowledge-Assistant-Rag.git
```

### 2. Navigate to the Project Directory

```bash
cd knowledge-Assistant-Rag
```

### 3. Install UV

If UV is not already installed, follow the official installation instructions:

https://docs.astral.sh/uv/getting-started/installation/

### 4. Install Project Dependencies

```bash
uv sync
```

### 5. Configure Environment Variables

Create a `.env` file in the project root directory.

Add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Get your API key from:

https://console.groq.com/keys

**Important:** Never upload your `.env` file or expose your API keys publicly.

### 6. Add Your PDF Document

Place your PDF document in the project root directory and name it:

```text
Python.pdf
```

The application currently uses this filename.

### 7. Run the Application

```bash
uv run python chat.py
```

## How It Works

The application follows a Retrieval-Augmented Generation workflow:

1. **Load PDF:** Extracts text from the PDF document.
2. **Split Text:** Divides the extracted text into chunks using a chunk size of 250 and overlap of 40.
3. **Generate Embeddings:** Converts document chunks into vector embeddings.
4. **Store Vectors:** Saves embeddings and document metadata in ChromaDB.
5. **Retrieve Context:** Searches the vector database and retrieves the four most relevant chunks for a user query.
6. **Generate Answer:** Sends the retrieved context and user question to the Groq LLM.
7. **Display Response:** Returns an answer with source references.

## Database Persistence

The application checks whether the ChromaDB collection already contains stored documents.

- On the first run, the PDF is read, split into chunks, and indexed in ChromaDB.
- On subsequent runs, the existing database is loaded without repeating PDF extraction and indexing.
- The vector database is stored locally in the `./chroma` directory.

**Note:** The current implementation checks whether the database is empty. If you replace or modify the PDF, the existing database will not automatically detect the changes. Rebuild the database to index updated documents.

## Usage

After starting the application, enter your question in the terminal:

```text
Knowledge Assistant is ready!

Ask something (type "q" to terminate): What is Python?

Answer:
Python is a programming language...
[Source 1]
```

To exit the application:

```text
q
```

## Security

- API keys are stored in environment variables.
- The `.env` file is excluded through `.gitignore`.
- The local virtual environment and ChromaDB storage are not committed to the repository.

## Future Improvements

- Support for multiple PDF documents.
- Web-based user interface.
- Improved retrieval accuracy.
- Conversation history and memory.
- PDF source page navigation.
- Automatic detection and re-indexing of updated documents.

*Built with Python, LangChain, Hugging Face, ChromaDB, and Groq.*
