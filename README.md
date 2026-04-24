# 🦜🔗 LangChain + Ollama Local: De 0 a RAG

Este repositorio es una guía paso a paso y un entorno de pruebas para aprender a orquestar Modelos de Lenguaje (LLMs) de forma **100% local y privada** usando Python, LangChain y Ollama.

## 🛠️ Requisitos Previos

1. Tener [Ollama](https://ollama.com/) instalado y ejecutándose.
2. Descargar los modelos necesarios desde tu terminal:
   ```bash
   ollama run gemma:2b
   ollama pull nomic-embed-text
Python 3.9 o superior.

## 🚀 Instalación y Configuración
## Clona este repositorio:

    ```Bash
    git clone <tu-url-del-repo>
    cd <nombre-de-tu-carpeta>
    Crea y activa un entorno virtual:

    Bash
    # Crear entorno
    python -m venv langchain_ollama_env

    # En Windows:
    .\langchain_ollama_env\Scripts\activate
    # En macOS/Linux:
    source langchain_ollama_env/bin/activate
    Instala las dependencias:

    pip install langchain langchain-ollama python-dotenv langchain-community chromadb pypdf
    ```

## 📂 Estructura del Proyecto
## El aprendizaje está dividido en módulos progresivos:

**conexion.py**: Configuración base de la conexión local con el modelo gemma:2b.

**1_cadena.py**: Introducción a PromptTemplates, OutputParsers y LCEL (LangChain Expression Language).

**2_memoria.py**: Implementación de historial conversacional persistente usando identificadores de sesión.

**3_tools.py**: Demostración de Tool Calling, permitiendo al modelo usar funciones de Python para evitar alucinaciones matemáticas.

**4_test_rag.py / 5_rag.py**: Scripts de ingesta de datos. Dividen documentos y los vectorizan en ChromaDB usando el motor de embeddings de Nomic.

**6_chat_rag.py**: Sistema RAG completo que responde preguntas basándose exclusivamente en los documentos vectorizados.