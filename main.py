from langchain_core.runnables import RunnablePassthrough
from clients import groq_client
from chain import (
    ask_vacation_planner,
    execute_composed_chain,
    execute_rag_chain,
)
from chatbot import get_chatbot_chain, execute_chatbot
from document_reader import load_txt, load_pdf
from embeddings import get_vector_store
from chunking import chunking
from clients import gemini_embedding_client


def main():
    client = groq_client()

    # Test vacation planner, output_type can be "text" or "json"
    # ask_vacation_planner(
    #     client, {"numero_dias": 5, "numero_criancas": 2, "atividade": "praia"}
    # )

    # Execute composed chain
    # response = execute_composed_chain(client)

    # print(f"\nCity Suggested: {response['city']}")
    # print("\n--- RESTAURANTES ---")
    # for r in response["restaurants"].restaurants:
    #     print(f"- {r}")

    # print("\n--- TOURIST ATTRACTIONS ---")
    # print(response["attractions"])
    # --- Chatbot Test (Simple Memory) ---
    # print("\n=== TESTANDO CHATBOT (MEMÓRIA) ===")

    # chatbot_chain = get_chatbot_chain(client)
    # execute_chatbot(chatbot_chain)

    # --- RAG Test ---
    embedding_client = gemini_embedding_client()
    documents_txt = load_txt("documentos/GTB_gold_Nov23.txt")
    documents_pdf = load_pdf()
    documents = documents_txt + documents_pdf
    chunks = chunking(documents)

    retriever = get_vector_store(chunks, embedding_client)
    res = execute_rag_chain(
        client,
        "Como devo proceder caso tenha um item roubado e tendo o cartão platinum?",
        retriever,
    )
    print("\n=== RESPOSTA DO CONSULTOR DE SEGURO ===")
    print(res)


if __name__ == "__main__":
    main()
