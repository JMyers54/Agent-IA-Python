from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever
#modelo de agente a utilizar
model = OllamaLLM(model="llama3.2")

#estructura de las respuestas
template = """
Eres un experto en responder preguntas sobre una pizzeria

Aqui hay algunas reseñas relevantes: {reviews}

Esta es la pregunta a responder: {question}
"""
#asignamos los prompts
prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

#creamos un ciclo para hacer las preguntas
while True:
    print("\n\n--------------------------------")
    question = input("Escribe tu pregunta (Q exit): ")
    print("\n\n")
    if question == "Q":
        break
#se recoge la pregunta y se le pasa al modelo y al vector con la base de datos local
    reviews = retriever.invoke(question)
    resultado = chain.invoke({"reviews": reviews, "question": question})
    print(resultado)