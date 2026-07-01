from langchain_ollama import ChatOllama
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from src.config import settings


def get_llm():
    """Get configured Ollama LLM instance with deterministic settings."""
    llm = ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=settings.temperature,
        top_p=settings.top_p,
    )
    return llm


def invoke_llm(system_prompt: str, user_prompt: str) -> str:
    """
    Invoke the LLM with a system and user prompt.
    
    Args:
        system_prompt: The system message
        user_prompt: The user message
        
    Returns:
        The LLM response as a string
    """
    llm = get_llm()
    messages: list[BaseMessage] = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ]
    response = llm.invoke(messages)
    return response.content
