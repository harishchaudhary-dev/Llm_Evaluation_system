from .indexing import vectore_store
from langchain.tools import tool

last_reterieved_context = []

@tool
def collecting_info(query:str)->str:
    """
    Search the PDF knowledge base and return relevant informnation for the user question
    """

    global last_reterieved_context

    docs = vectore_store.similarity_search(query,k=3)
    #save the Real reterieved chunks

    last_reterieved_context = [docs.page_content for doc in docs]

    return "\n\n".join(last_reterieved_context)