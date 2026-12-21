from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
import os
import shutil
from langchain_chroma import Chroma
from langchain_community.embeddings import GPT4AllEmbeddings

BASE_DIR = Path(__file__).parent              # the RAG folder, wherever you run from
DATA_PATH = str(BASE_DIR / "data")
CHROMA_PATH = str(BASE_DIR / "chroma")

gpt4all_embeddings = GPT4AllEmbeddings(
    model_name="all-MiniLM-L6-v2.gguf2.f16.gguf",
    gpt4all_kwargs={'allow_download': True}
)

def save_to_chroma(chunks: list[Document]):
    "Clear previous db, and save the new db."
    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)

    # create db
    db = Chroma.from_documents(
        chunks, gpt4all_embeddings, persist_directory=CHROMA_PATH
    )
    
    print(f"Saved {len(chunks)} chunks to {CHROMA_PATH}.")

def load_documents():
    """Load PDF documents from a folder."""
    loader = DirectoryLoader(DATA_PATH, glob="*.pdf", loader_cls=PyPDFLoader)  #load PDF from the script folder
    return loader.load()

def split_text(documents: list[Document]):   #tells criteria to break it in to 600 token size and overlap so replies dont get cut off
    """Split documents into chunks of 300 characters, with 100 overlapping."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=200,
        length_function=len,
        add_start_index=True,
    )

    chunks = text_splitter.split_documents(documents)       #the method to actual breeak file in to chunkcs
    print(f"Split {len(documents)} documents into {len(chunks)} chunks.")
    return chunks

if __name__ == "__main__":          #loads document and calls chunk function
    documents = load_documents()
    chunks = split_text(documents)
    save_to_chroma(chunks)      # indented so it only runs when you run this file, not on import
