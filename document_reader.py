from langchain_community.document_loaders import TextLoader, PyPDFLoader
import glob


def load_txt(file_path: str):
    loader = TextLoader(file_path, encoding="utf-8")
    return loader.load()


def load_pdf():
    return [
        doc
        for path in glob.glob("./documentos/*.pdf")
        for doc in PyPDFLoader(path).load()
    ]
