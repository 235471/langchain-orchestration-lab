from langgraph.graph import StateGraph, START, END
from langchain_core.runnables import RunnableConfig
from model import State
from functools import partial
from clients import groq_client
from chain import router_chain, beach_chain, city_chain, mountain_chain


async def router_node(state: State, config: RunnableConfig, chain):
    result = await chain.ainvoke({"input": state["input"]}, config)
    return {"route": result}


async def beach_node(state: State, config: RunnableConfig, chain):
    result = await chain.ainvoke({"input": state["input"]}, config)
    return {"answer": result}


async def city_node(state: State, config: RunnableConfig, chain):
    result = await chain.ainvoke({"input": state["input"]}, config)
    return {"answer": result}


async def mountain_node(state: State, config: RunnableConfig, chain):
    result = await chain.ainvoke({"input": state["input"]}, config)
    return {"answer": result}


def choose_node(state: State):
    return state["route"].strip().lower()


def get_nodes_graph(client):

    graph = StateGraph(State)

    # Injecting dependencies
    graph.add_node("router", partial(router_node, chain=router_chain(client)))
    graph.add_node("beach", partial(beach_node, chain=beach_chain(client)))
    graph.add_node("city", partial(city_node, chain=city_chain(client)))
    graph.add_node("mountain", partial(mountain_node, chain=mountain_chain(client)))

    graph.add_edge(START, "router")

    graph.add_conditional_edges(
        "router",
        choose_node,
    )

    graph.add_edge("beach", END)
    graph.add_edge("city", END)
    graph.add_edge("mountain", END)

    return graph.compile()
