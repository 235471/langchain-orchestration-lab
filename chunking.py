from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunking(documents):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    return text_splitter.split_documents(documents)