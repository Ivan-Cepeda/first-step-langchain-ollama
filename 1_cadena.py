'''from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from conexion import obtener_modelo

#Inicializamos el modelo
llm = obtener_modelo()

#def obtener_plantilla(tema):
plantilla = """Eres profesor experto en chistes de {tema}, responde cualquier pregunta, 
                haciendo analogía a la {tema}, y luego cuenta un chiste relacionado"""
#    return plantilla

prompt = PromptTemplate(
    input_variables=["tema"],
    template=plantilla
)

#Instanciamos el parser de salida
parser = StrOutputParser()

#construccióón de la cadena de procesamiento

cadena = prompt | llm | parser

#Invocamos la cadena con un tema específico
resultado = cadena.invoke({"tema":"tecnología"})
print(resultado)'''
#-------------------------------------------------------------------
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. Importamos nuestra configuración modularizada
from conexion import obtener_modelo

# 2. Instanciamos el modelo llamando a nuestra función
llm = obtener_modelo()

# 3. Creamos la plantilla
plantilla = """
Eres experto en chistes sobre {tema}.
Por favor, explica de forma graciosa qué es {concepto}. 
finaliza con un chiste sobre {tema}. 
limita tu respuesta a un solo párrafo.
"""

prompt = PromptTemplate(
    input_variables=["tema", "concepto"],
    template=plantilla
)

# 4. Instanciamos el parser
parser = StrOutputParser()

# 5. Construimos la cadena usando LCEL (Plantilla -> Modelo -> Parser)
cadena = prompt | llm | parser

# 6. Invocamos la cadena
print("Generando Respuesta...\n")
resultado = cadena.invoke({
    "tema": "Programación en JS",
    "concepto": "POO"
})

print(resultado)