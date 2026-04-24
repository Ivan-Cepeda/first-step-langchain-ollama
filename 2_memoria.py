from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from conexion import obtener_modelo

# 1. Instanciamos el modelo modular
llm = obtener_modelo()

# 2. Creamos un prompt preparado para chat (ChatPromptTemplate)
# MessagesPlaceholder es el "hueco" donde LangChain inyectará el historial
prompt = ChatPromptTemplate.from_messages([
    ("system", "Eres un asistente conciso y amigable."),
    MessagesPlaceholder(variable_name="historial"),
    ("human", "{pregunta}")
])

# 3. Nuestra cadena base
cadena = prompt | llm | StrOutputParser()

# 4. Almacén de memoria (En producción esto sería una base de datos como Redis o PostgreSQL)
store = {}

def obtener_historial_sesion(session_id: str):
    """Busca el historial de una sesión. Si no existe, lo crea."""
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

# 5. Envolvemos nuestra cadena con la magia del historial
cadena_con_memoria = RunnableWithMessageHistory(
    cadena,
    obtener_historial_sesion,
    input_messages_key="pregunta",
    history_messages_key="historial"
)

# --- PRUEBAS ---
print("Iniciando chat...")
configuracion = {"configurable": {"session_id": "sesion_ivan_001"}}

# Pregunta 1
print("\nTú: Hola, me llamo Iván y mi color favorito es el azul.")
respuesta1 = cadena_con_memoria.invoke(
    {"pregunta": "Hola, me llamo Iván y mi color favorito es el azul."},
    config=configuracion
)
print(f"Gemma: {respuesta1}")

# Pregunta 2 (Aquí probamos si tiene memoria)
print("\nTú: ¿Recuerdas cómo me llamo y cuál es mi color favorito?")
respuesta2 = cadena_con_memoria.invoke(
    {"pregunta": "¿Recuerdas cómo me llamo y cuál es mi color favorito?"},
    config=configuracion
)
print(f"Gemma: {respuesta2}")