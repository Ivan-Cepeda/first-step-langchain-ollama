from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings

# 1. Cargamos tu poema
print("Cargando el documento...")
# Usamos encoding="utf-8" para evitar problemas con tildes o eñes en español
loader = TextLoader("documento.txt", encoding="utf-8")
documento = loader.load()

# 2. Dividimos el texto en fragmentos (chunks)
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500, # Cantidad máxima de caracteres por fragmento
    chunk_overlap=50 # Cuántos caracteres se repiten entre un fragmento y el siguiente
)
fragmentos = text_splitter.split_documents(documento)
print(f"El poema se dividió en {len(fragmentos)} fragmentos.")

# 3. Configuramos el motor de embeddings
motor_embeddings = OllamaEmbeddings(model="nomic-embed-text")

# 4. Creamos la base de datos vectorial y guardamos los vectores
print("Vectorizando y guardando en ChromaDB...")
base_de_datos = Chroma.from_documents(
    documents=fragmentos,
    embedding=motor_embeddings,
    persist_directory="./chroma_db" # Esto guarda la base de datos en tu disco duro
)

print("¡Base de datos lista para ser consultada!")