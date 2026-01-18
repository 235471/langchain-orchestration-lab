from utils import generate_id
from langchain_community.vectorstores import Chroma
import os
import time

PERSIST_DIRECTORY = "db_chroma"


def get_vector_store(chunks, embedding_client):
    """
    Cria ou carrega um banco de vetores persistente com deduplicação por Hash.
    """
    # 1. Inicializa o Chroma (carrega do disco se existir)
    vector_store = Chroma(
        persist_directory=PERSIST_DIRECTORY, embedding_function=embedding_client
    )

    if chunks:
        # 2. Gera os IDs para os novos chunks
        # Usamos o conteúdo da página para o Hash
        ids = [generate_id(chunk.page_content) for chunk in chunks]

        # 3. Verifica o que já existe no banco
        existing_items = vector_store.get(ids=ids)
        existing_ids = set(existing_items["ids"])

        # 4. Filtra apenas o que é realmente novo
        new_chunks = []
        new_ids = []
        for i, doc_id in enumerate(ids):
            if doc_id not in existing_ids:
                new_chunks.append(chunks[i])
                new_ids.append(doc_id)

        # 5. Adiciona apenas os novos
        if new_chunks:
            # add 90 chunks per minute to avoid rate limit
            print(f"--- Adding {len(new_chunks)} new documents to the database ---")
            for i in range(0, len(new_chunks), 95):
                vector_store.add_documents(new_chunks[i:i+95], ids=new_ids[i:i+95])
                time.sleep(62)
        else:
            print("--- No new documents to add (already exist in the database) ---")

    return vector_store.as_retriever(search_kwargs={"k": 3})
