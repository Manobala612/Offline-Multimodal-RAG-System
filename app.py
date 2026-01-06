import os
from ingestion.doc_loader import load_document
from ingestion.image_ocr import extract_text_from_image
from ingestion.audio_stt import extract_text_from_audio
from ingestion.text_chunker import chunk_text

from embeddings.embedder import Embedder
from vectordb.vector_store import VectorStore
from retrieval.retriever import Retriever
from llm.local_llm import LocalLLM





def ingest_files():
    all_text = ""

    if os.path.exists("data/documents"):
        for file in os.listdir("data/documents"):
            path = os.path.join("data/documents", file)
            all_text += load_document(path) + "\n"

    if os.path.exists("data/images"):
        for file in os.listdir("data/images"):
            path = os.path.join("data/images", file)
            all_text += extract_text_from_image(path) + "\n"

    if os.path.exists("data/audio"):
        for file in os.listdir("data/audio"):
            path = os.path.join("data/audio", file)
            all_text += extract_text_from_audio(path) + "\n"

    return all_text.strip()



def build_prompt(context_chunks, question):
    context_text = "\n\n".join(context_chunks)

    return f"""
        You are an assistant that answers questions ONLY using the provided context.
        Do NOT add information that is not present in the context.
        If the answer is not found in the context, say:
        "Information not found in the provided data."

        Context:
        {context_text}

        Question:
        {question}

        Answer:
        """.strip()


def main():
    print("Ingesting files...")
    text = ingest_files()

    print("Chunking text...")
    chunks = chunk_text(text)

    print("Generating embeddings...")
    embedder = Embedder()
    embeddings = embedder.embed_texts(chunks)

    print("Storing in vector database...")
    vector_store = VectorStore(embeddings.shape[1])
    vector_store.add_embeddings(embeddings, chunks)

    retriever = Retriever(embedder, vector_store)
    llm = LocalLLM()   
    while True:
        query = input("\nAsk a question (or type 'exit'): ").strip()
        if query.lower() == "exit":
            break

        context = retriever.retrieve(query, top_k=5)

        if not context:
            print("\nAnswer:\nInformation not found in the provided data.")
            continue

        answer = llm.generate_answer(query, context)

        print("\nAnswer:\n")
        print(answer)


if __name__ == "__main__":
    main()
