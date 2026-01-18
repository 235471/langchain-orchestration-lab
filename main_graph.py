from clients import groq_client
import asyncio
from lang_graph import get_nodes_graph


async def main():
    client = groq_client()
    # Router
    graph = get_nodes_graph(client)

    print("--- Teste: Praia ---")
    response_beach = await graph.ainvoke(
        {"input": "Quero ir para uma praia paradisíaca."}
    )
    print(f"Rota escolhida: {response_beach.get('route')}\n")
    print(f"Resposta: {response_beach.get('answer')}\n")

    print("\n--- Teste: Montanha ---")
    response_mountain = await graph.ainvoke(
        {"input": "Gosto de escalar montanhas altas."}
    )
    print(f"Rota escolhida: {response_mountain.get('route')}\n")
    print(f"Resposta: {response_mountain.get('answer')}\n")


if __name__ == "__main__":
    asyncio.run(main())
