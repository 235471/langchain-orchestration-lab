from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from prompts import AI_PROMPT_CONTEXTUALIZE, AI_PROMPT
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

# Session store (in-memory)
store = {}


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]


def get_chatbot_chain(llm):
    """
    Creates a chatbot chain with memory using LCEL and Session Management.
    Flow: Contextualization -> Generation
    """

    # 1. Contextualization: History + Question -> Standalone Question
    contextualize_chain = AI_PROMPT_CONTEXTUALIZE | llm | StrOutputParser()

    # 2. Generation: Standalone Question -> Answer
    bot_chain = AI_PROMPT["rag_instructor"] | llm | StrOutputParser()

    # 3. Base Chain: Mixes contextualization and generation
    base_chain = RunnablePassthrough.assign(input=contextualize_chain) | bot_chain

    # 4. Session-aware Chain
    # We wrap the base chain with RunnableWithMessageHistory
    return RunnableWithMessageHistory(
        base_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
    )


def execute_chatbot(chatbot_chain):
    session_id = input("Enter session ID (default: 'user1'): ") or "user1"

    while True:
        user_input = input("User: ")
        if user_input.lower() in {"exit", "quit", ""}:
            break

        # We pass the session_id as part of the config
        chat_response = chatbot_chain.invoke(
            {"input": user_input},
            config={"configurable": {"session_id": session_id}},
        )

        print(f"\n Chatbot: {chat_response} \n")
