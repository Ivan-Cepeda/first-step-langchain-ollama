from langchain_ollama import ChatOllama

def obtener_modelo():
    """Configura y retorna la conexión al modelo local."""
    return ChatOllama(
        model="gemma4:e2b",
        temperature=0.7 
    )