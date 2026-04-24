from langchain_ollama import OllamaEmbeddings

# LangChain envuelve el modelo de Ollama para usarlo en nuestro sistema
motor_embeddings = OllamaEmbeddings(model="nomic-embed-text")

# Prueba rápida para ver qué hace internamente la herramienta de LangChain
vector = motor_embeddings.embed_query("Hola mundo")
print(f"La frase 'Hola mundo' se convirtió en una lista de {len(vector)} coordenadas numéricas.")
print(f"Primeros 5 números: {vector[:5]}")