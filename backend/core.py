import os
from typing import Any, Dict

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.messages import ToolMessage
from langchain.tools import tool
from langchain_pinecone import Pinecone
from langchain_openai import OpenAIEmbeddings

load_dotenv()

embeddings=OpenAIEmbeddings(
    model="text-embedding-3-small", show_progress_bar=False, chunk_size=50, retry_min_seconds=10
)

vectorestore = Pinecone(index_name="langchain-docs-2025", embedding=embeddings)

model = init_chat_model("gpt-5.2", model_provider="openai")

@tool(response_format="content_and_artifact")
def retrieve_context(query: str):
    """Retrieve relevant documentation from the vector store based on the query."""
    #Retrieve top 4 relevant documents
    retrieved_docs = vectorestore.as_retriever().invoke(query, k=4)

    #Seriealize documents for the model
    seerialized= "\n\n".join(
        (f"Source: {doc.metadata.get('source', 'unknown')}\n\nContent: {doc.page_content}") 
        for doc in retrieved_docs
    )
    
    return seerialized, retrieved_docs

def run_llm(query:str) -> Dict[str, Any]:
    """Run the RAG pipeline to answer a query using retrieved documentation.
    
    Args:
        query: The user's question.
        
    Returns:
        Dictionary containing:
            - answer: The generated answer from the LLM.
            - context: List of retrieved documents used as context.
    
    """
    # Create the agent with the model and retrieval tool
    system_prompt = (
        "You are a helpful asssitant that answers questions about Langchain documentation. "
        "you have access to a tool that retrieves relevant documentation based on the user's query."
        "Use the tool to dfind relavant information and provide accurate answers."
        "Aleays cite the sources you use in your answers."
        "If you cannot find the answer in the documentation, say so."
    )
    
    agent = create_agent(model, tools=[retrieve_context], system_prompt=system_prompt)
    
    # Build messages list
    messages = [{"role": "user", "content": query}]
    
    # Invoke the agent
    response = agent.invoke({"messages": messages})
    
    #Extract the answer from the last AI message
    answer = response["messages"][-1].content
    
    #Extract the context documents from the tool message
    context_docs = []
    for message in response["messages"]:
        # check if this a ToolMessage with artifact
        if isinstance(message, ToolMessage) and hasattr(message, "artifact"):
            # the articat should contain the list of document objects
            if isinstance(message.artifact, list):
                context_docs.extend(message.artifact)
                
    return {
        "answer": answer,
        "context": context_docs
    }
    
if __name__ == "__main__":
    #Example usage
    query = "What are deep agents in Langchain?"
    result = run_llm(query)
    
    print(result)