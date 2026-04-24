from langchain_core.tools import tool
from conexion import obtener_modelo

# 1. Definimos nuestra herramienta. 
# El texto entre """ """ es CRUCIAL, es la instrucción que lee el modelo.
@tool
def calculadora_magica(a: int, b: int) -> int:
    """Suma dos números enteros. Úsala siempre que el usuario te pida sumar."""
    print(f"\n[Sistema: Ejecutando calculadora interna para {a} + {b}]")
    return a + b

# 2. Obtenemos el modelo y lo vinculamos con la herramienta
llm = obtener_modelo()
llm_con_herramientas = llm.bind_tools([calculadora_magica])

# 3. Le hacemos una pregunta al modelo que requiere cálculo
print("Tú: ¿Cuánto es 1453 más 2212?")
respuesta = llm_con_herramientas.invoke("¿Cuánto es 1453 más 2212?")

# 4. Veamos qué decidió hacer el modelo
print("\nDecisión del modelo:")
print(respuesta.tool_calls)

# 5. Extraemos la primera instrucción de la lista de decisiones
decision = respuesta.tool_calls[0]

# 6. Ejecutamos nuestra herramienta de Python pasándole los argumentos (args)
resultado_real = calculadora_magica.invoke(decision["args"])

print(f"\nResultado matemático ejecutado por Python: {resultado_real}")