from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.globals import set_debug
from model import Roteiro, City, Restaurants
from prompts import (
    AI_PROMPT,
    AI_PROMPT_CITY,
    AI_PROMPT_RESTAURANTS,
    AI_PROMPT_TOURISTIC_ATTRACTIONS,
)
from langchain_core.exceptions import OutputParserException
from utils import with_output_instructions, format_docs
from operator import itemgetter

# Enable debug mode
# set_debug(True)

output_parser = {
    "str": StrOutputParser(),
    "json": PydanticOutputParser(pydantic_object=Roteiro),
    "json_city": PydanticOutputParser(pydantic_object=City),
    "json_restaurants": PydanticOutputParser(pydantic_object=Restaurants),
}


def ask_ai(chain, variables):
    try:
        response = chain.invoke(variables)
    except OutputParserException as e:
        print(f"Erro ao parsear a resposta: {e}")
        return

    return response


def ask_vacation_planner(client, variables, output_type="str"):

    if output_type not in output_parser:
        raise ValueError(f"output_type inválido: {output_type}")

    args = {
        "client": client,
        "template": AI_PROMPT["vacation_planner"],
        "output_type": output_type,
    }

    if output_type == "json":
        args["model"] = Roteiro

    vacation_planner_chain = compose_chain(**args)

    response = ask_ai(vacation_planner_chain, variables)

    # Se a resposta for um objeto, printar o roteiro
    if isinstance(response, Roteiro):
        print("=== ROTEIRO ===")
        for dia in response.roteiro:
            print(f"- {dia}")

        print("\n=== MOTIVO ===")
        print(response.motivo)
    else:
        print("=== RESPOSTA TEXTO ===")
        print(response)

    return response


def ask_city(client):
    return compose_chain(
        client,
        AI_PROMPT_CITY,
        output_type="json_city",
        model=City,
    )


def ask_restaurants(client):
    return compose_chain(
        client,
        AI_PROMPT_RESTAURANTS,
        output_type="json_restaurants",
        model=Restaurants,
    )


def ask_touristic_attractions(client):
    return compose_chain(
        client,
        AI_PROMPT_TOURISTIC_ATTRACTIONS,
        output_type="str",
    )


def compose_chain(client, template, output_type="str", model=None):
    if output_type not in output_parser:
        raise ValueError(f"output_type inválido: {output_type}")

    parser = output_parser[output_type]
    template = with_output_instructions(template, parser, model)

    return template | client | parser


def execute_composed_chain(client):
    chain_city = ask_city(client)
    chain_restaurants = ask_restaurants(client)
    chain_attractions = ask_touristic_attractions(client)

    # 1. Start with a dictionary to allow .assign()
    # 2. Sequential execution while maintaining state
    composed_chain = (
        RunnablePassthrough.assign(city_obj=chain_city)
        | RunnablePassthrough.assign(city=lambda x: x["city_obj"].city)
        | RunnablePassthrough.assign(
            restaurants=chain_restaurants,
            attractions=chain_attractions,
        )
    )

    print("=== Executing Composed Chain ===")
    response = ask_ai(composed_chain, {"atividade": "artes"})
    return response


def beach_chain(client):
    return compose_chain(
        client,
        AI_PROMPT["beach"],
        output_type="str",
    )


def city_chain(client):
    return compose_chain(
        client,
        AI_PROMPT["city"],
        output_type="str",
    )


def mountain_chain(client):
    return compose_chain(
        client,
        AI_PROMPT["mountain"],
        output_type="str",
    )


def router_chain(client):
    return compose_chain(
        client,
        AI_PROMPT["router"],
        output_type="str",
    )


def get_consultor_seguro_chain(client):
    return compose_chain(
        client,
        AI_PROMPT["consultor_seguro"],
        output_type="str",
    )


def execute_rag_chain(client, question, retriever):
    base_chain = get_consultor_seguro_chain(client)

    full_chain = {
        "contexto": itemgetter("query") | retriever | format_docs,
        "query": itemgetter("query"),
    } | base_chain
    
    return ask_ai(full_chain, {"query": question})
