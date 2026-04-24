from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from conexion import obtener_modelo

# 1. Reconectamos con nuestra base de datos local
motor_embeddings = OllamaEmbeddings(model="nomic-embed-text")
base_de_datos = Chroma(persist_directory="./chroma_db", embedding_function=motor_embeddings)

# 2. Convertimos la base de datos en un "Buscador" (Retriever)
# search_kwargs={"k": 2} le dice que solo nos traiga los 2 fragmentos más relevantes
buscador = base_de_datos.as_retriever(search_kwargs={"k": 2})

# 3. Traemos a Gemma
llm = obtener_modelo()

# 4. El Prompt RAG: La regla de oro aquí es restringir al modelo
plantilla_rag = """
Eres un asistente experto en analizar textos. 
Responde a la pregunta basándote ÚNICAMENTE en el siguiente contexto extraído de un documento.
Si la respuesta no está en el contexto, di "El texto no menciona nada al respecto". No inventes nada.

Contexto:
{contexto}

Pregunta: {pregunta}
"""
prompt = PromptTemplate.from_template(plantilla_rag)

# 5. Función auxiliar para extraer el texto limpio de los resultados de búsqueda
def formatear_documentos(documentos):
    return "\n\n".join(doc.page_content for doc in documentos)

# 6. Construimos la Cadena RAG completa usando LCEL
cadena_rag = (
    # Aquí la magia: Asignamos el contexto buscando en la BD, y pasamos la pregunta tal cual
    {"contexto": buscador | formatear_documentos, "pregunta": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# --- PRUEBA ---
# Escribe aquí una pregunta sobre tu poema
pregunta_usuario = "¿Qué se dice sobre el silicio?" 

print(f"Tu pregunta: {pregunta_usuario}\n")
print("Buscando en ChromaDB y analizando con Gemma...")

respuesta = cadena_rag.invoke(pregunta_usuario)
print(f"\nGemma dice:\n{respuesta}")