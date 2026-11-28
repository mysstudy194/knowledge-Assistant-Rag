
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

import hashlib
import dotenv
import os

from openai import OpenAI


# ==========================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==========================================

dotenv.load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY is missing. Check your .env file.")


# ==========================================
# 2. GROQ API CONFIGURATION
# ==========================================

client = OpenAI(
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1"
)


# ==========================================
# 3. HUGGINGFACE EMBEDDING MODEL
# ==========================================

print("Loading embedding model...")

model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={"normalize_embeddings": True}
)


# ==========================================
# 4. CHROMADB VECTOR STORE
# ==========================================

vectorstore = Chroma(
    collection_name="python_data",
    embedding_function=model,
    persist_directory="./chroma",
    collection_metadata={"hnsw:space": "cosine"}
)


# ==========================================
# 5. TEXT SPLITTER
# ==========================================

splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=250,
    chunk_overlap=40
)


# ==========================================
# 6. GENERATE UNIQUE DOCUMENT IDS
# ==========================================

def generate_id(docs):

    ids = []

    for index, doc in enumerate(docs):

        unique_text = (
            f"{doc.metadata.get('source', '')}_"
            f"{doc.metadata.get('page', '')}_"
            f"{index}_"
            f"{doc.page_content}"
        )

        unique_id = hashlib.sha256(
            unique_text.encode("utf-8")
        ).hexdigest()

        ids.append(unique_id)

    return ids


# ==========================================
# 7. READ PDF FILE
# ==========================================

def read_pdf_file(file_name):

    reader = PdfReader(file_name)

    docs = []

    for index, page in enumerate(reader.pages):

        text = page.extract_text() or ""

        if not text.strip():
            continue

        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": file_name,
                    "page": index + 1
                }
            )
        )

    return docs


# ==========================================
# 8. INDEX PDF ONLY IF DATABASE IS EMPTY
# ==========================================

def index_pdf_if_needed(pdf_file):

    stored_count = vectorstore._collection.count()

    if stored_count > 0:

        print("\nExisting database found!")
        print(f"Loaded {stored_count} stored chunks.")
        print("PDF reading and indexing skipped.")

        return

    print("\nFirst-time setup: Reading PDF...")

    docs = read_pdf_file(pdf_file)

    if not docs:
        raise ValueError("No readable text found in the PDF.")

    print(f"Loaded {len(docs)} pages.")

    chunks = splitter.split_documents(docs)

    print(f"Created {len(chunks)} chunks.")

    ids = generate_id(chunks)

    vectorstore.add_documents(
        documents=chunks,
        ids=ids
    )

    print("Documents stored successfully!")


# ==========================================
# 9. GENERATE LLM ANSWER
# ==========================================

def llm(query, context):

    system_prompt = f"""
You are a helpful information assistant.

Answer the user's question using ONLY the
provided source documents.

Rules:

1. Use only information from the provided sources.
2. If the sources do not contain enough information,
   say exactly:
   "I don't have enough information to answer this question."
3. Cite information using [Source N].
4. Mention contradictions between sources.
5. Keep answers concise and easy to understand.
6. Never speculate or make assumptions.
7. Do not invent information.

Sources:

{context}
"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query}
    ]

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        temperature=0.3,
        messages=messages
    )

    answer = response.choices[0].message.content

    if not answer or not answer.strip():
        return "The AI model returned an empty response. Please try again."

    return answer.strip()


# ==========================================
# 10. MAIN FUNCTION
# ==========================================

def main():

    pdf_file = "Python.pdf"

    if not os.path.exists(pdf_file):
        raise FileNotFoundError(
            f"{pdf_file} was not found in the project folder."
        )

    # Index only if database is empty
    index_pdf_if_needed(pdf_file)

    print("\nKnowledge Assistant is ready!")

    # ======================================
    # 11. QUESTION AND ANSWER LOOP
    # ======================================

    while True:

        user_input = input(
            '\nAsk something (type "q" to terminate): '
        ).strip()

        if user_input.lower() == "q":
            print("Good Luck!")
            break

        if not user_input:
            print("Please enter a question.")
            continue

        try:

            retrieved_chunks = (
                vectorstore.similarity_search_with_score(
                    user_input,
                    k=4
                )
            )

            if not retrieved_chunks:
                print("No relevant information found.")
                continue

            parts = []

            for i, (doc, score) in enumerate(retrieved_chunks):

                parts.append(
                    f"[Source {i+1}]\n"
                    f"Page: {doc.metadata.get('page', '?')}\n"
                    f"Distance: {score:.3f}\n"
                    f"Content: {doc.page_content}"
                )

            context = "\n\n-----\n\n".join(parts)

            answer = llm(user_input, context)

            print("\nAnswer:")
            print(answer)

        except Exception as error:

            print("\nSomething went wrong:")
            print(error)


# ==========================================
# 12. RUN PROGRAM
# ==========================================

if __name__ == "__main__":
    main()
