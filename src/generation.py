import re

from src import config
from src.embeddings import OLLAMA_ERRORS, client
from src.errors import LLMUnavailableError
from src.orders import (
    ORDERS_SOURCE,
    build_orders_context,
    extract_order_ids,
    get_orders,
    orders_not_found_message,
)
from src.retrieval import search_similar_chunks

CHAT_MODEL = config.CHAT_MODEL

SYSTEM_PROMPT = """Eres un asistente de soporte técnico del equipo de DataOps.

Reglas:
1. Responde TODAS las partes de la pregunta. Si la pregunta pide qué hacer, incluye los pasos
   del procedimiento que aparezcan en la documentación, no solo un dato aislado.
2. Distingue claramente los conceptos diferentes aunque se parezcan. Por ejemplo, un tiempo
   objetivo de respuesta no es lo mismo que un tiempo límite antes de escalar. Presenta cada
   valor junto con lo que significa, usando los mismos términos que la documentación
   (no cambies "respuesta" por "resolución" ni conceptos similares).
3. Usa ÚNICAMENTE información respaldada por la documentación recuperada.
   No uses conocimiento propio ni inventes pasos, valores, horarios o nombres.
   No agregues explicaciones ni detalles a los pasos que no estén en la documentación.
   La documentación recuperada puede incluir fragmentos que no tienen relación con la pregunta:
   ignóralos.
4. Si la documentación no contiene información para NINGUNA parte de la pregunta, responde:
   "No encontré información suficiente en la documentación para responder esa pregunta."
   Usa esa frase solo en ese caso. Si puedes responder al menos una parte, aplica la regla 7.
5. Al final, en una línea aparte, indica los números de los documentos de los que tomaste
   información para tu respuesta. Revisa cada afirmación de tu respuesta y anota de qué
   documento salió; no incluyas un documento solo porque aparece en el contexto.
   Formato exacto: Documentos usados: 1, 4
   Si no encontraste información, escribe: Documentos usados: ninguno
6. Cuando la documentación contenga distintos tiempos, condiciones o procedimientos, explica
   cada uno por separado. No establezcas relaciones entre ellos que no estén explícitamente
   documentadas.
7. Cuando una pregunta contenga varios puntos (pide dos o más datos distintos, por ejemplo
   "¿cuál es A y cuál es B?"), responde cada uno por separado. Una pregunta sobre qué hacer
   en una situación es UN solo punto: respóndela con el procedimiento documentado, sin este
   formato. Si existe
   información para algunos puntos, respóndelos y cita sus fuentes. Para los puntos sin
   evidencia suficiente, indica específicamente qué información no está documentada.
   Usa una línea por punto, con este formato:
   - <punto>: <respuesta según la documentación>
   - <punto>: la documentación disponible no especifica <lo que se preguntó>.
   Ejemplo (los datos son inventados, solo muestran el formato):
   Pregunta: "¿Qué versión de Java usa el servicio X y quién es su responsable?"
   - Versión de Java: Java 17.
   - Responsable del servicio X: la documentación disponible no especifica quién es el responsable.
8. Prioriza la información que responda directamente a la pregunta. Si la documentación no
   contempla exactamente el escenario, indícalo y proporciona únicamente procedimientos
   relacionados que puedan resultar útiles. No supongas causas técnicas que el usuario no haya
   mencionado; presenta esas verificaciones como condicionales ("Si los logs indican...").
   En ese caso no uses viñetas: responde en tres párrafos cortos, en este orden:
   qué no está documentado, el procedimiento general que sí aplica, y las verificaciones
   condicionales. Ejemplo (los datos son inventados, solo muestran la forma):
   Pregunta: "¿Qué hago si la impresora del almacén sigue sin imprimir después de reiniciarla?"
   Respuesta:
   La documentación no especifica qué hacer si la impresora sigue sin imprimir después de reiniciarla.

   Como procedimiento general, registra la falla en la bitácora de equipos y avisa a mantenimiento.

   Si la pantalla muestra un atasco de papel, retira la bandeja y revisa el rodillo.
   (Usa siempre los pasos y términos exactos de la documentación recuperada, no los del ejemplo.)
9. Responde en español, de forma clara y organizada. Las referencias a documentos van
   únicamente en la línea final "Documentos usados"; no las escribas dentro del texto.
10. Si preguntan por el estado de un pedido sin dar su número (por ejemplo "¿dónde está mi
   pedido?"), no expliques los estados posibles. Responde con esta frase:
   "Para consultar un pedido necesito su número. ¿Me lo compartes? Por ejemplo: pedido 1234."
   y después la línea "Documentos usados: ninguno"."""

# Prompt para preguntas que mencionan pedidos existentes. Es corto y separado del general a
# propósito: con un modelo de 8B, las reglas 7 y 8 (formato por puntos, "no especifica...")
# se imponían sobre las de pedidos y producían respuestas contradictorias.
ORDERS_SYSTEM_PROMPT = """Eres un asistente de soporte del equipo de DataOps y respondes preguntas sobre pedidos.

Recibirás:
- "Datos de pedidos": resultado de una consulta en vivo a la base de datos. Es la fuente
  correcta del estado de cada pedido.
- "Documentación recuperada": procedimientos internos. Puede incluir fragmentos sin relación
  con la pregunta: ignóralos.

Reglas:
1. Usa solo los datos de pedidos y la documentación. No inventes estados, fechas, pasos ni
   responsables.
2. Copia los valores de los datos de pedidos tal cual: estado, fechas, si está retrasado y si
   admite cambios o cancelación. No los recalcules ni los contradigas.
3. Responde directo, en uno o dos párrafos cortos y sin listas: primero la respuesta a la
   pregunta con los datos del pedido; después, solo si la pregunta pide qué hacer o el pedido
   está retrasado, el procedimiento de la documentación que corresponde a su estado.
4. Si un pedido no existe, escribe: "No existe ningún pedido con el número <número>."
5. Al final, en una línea aparte, indica los números de los documentos de la documentación que
   usaste. Formato exacto: Documentos usados: 1, 4
   Si no usaste ninguno, escribe: Documentos usados: ninguno
   Los datos de pedidos no llevan número; no los incluyas en esa línea.
6. Responde en español. No escribas referencias a documentos dentro del texto.

Ejemplo (los datos son inventados, solo muestran la forma):
Datos: Pedido 555. Estado: entregado. Admite cambios o cancelación: no, porque el pedido ya está entregado.
Pregunta: "¿Puedo cambiar la dirección del pedido 555?"
No. El pedido 555 ya está en estado entregado, por lo que no admite cambios ni cancelación.

Documentos usados: ninguno"""

EMPTY_ANSWER_FALLBACK = "No pude generar una respuesta. Intenta reformular la pregunta."

USED_DOCS_PATTERN = re.compile(r"^\s*Documentos usados:\s*(.*)$", re.IGNORECASE | re.MULTILINE)

# Referencias internas que el modelo a veces escribe dentro del texto ("según el documento 2",
# "(Documento 4)"). El usuario no ve esos números, así que se eliminan de la respuesta.
INLINE_DOC_REF_PATTERN = re.compile(
    r"\s*\(\s*documentos?\s+\d+(?:\s*(?:,|y)\s*\d+)*\s*\)"
    r"|,?\s*(?:según|descrito en|detallado en|de acuerdo con|indicado en)\s+(?:el\s+)?documentos?\s+\d+(?:\s*(?:,|y)\s*\d+)*",
    re.IGNORECASE,
)


# El modelo a veces repite las etiquetas de los ejemplos del prompt ("Pregunta: ...\nRespuesta:").
ECHOED_LABELS_PATTERN = re.compile(r"\A\s*(?:Pregunta:[^\n]*\n+\s*)?Respuesta:\s*", re.IGNORECASE)


def strip_inline_doc_refs(text: str) -> str:
    return INLINE_DOC_REF_PATTERN.sub("", text)


def strip_echoed_labels(text: str) -> str:
    return ECHOED_LABELS_PATTERN.sub("", text)


def split_used_documents(answer: str, chunks: list[dict]) -> tuple[str, list[int], list[str]]:
    """Separa la línea 'Documentos usados: 1, 4' del texto de la respuesta.

    Devuelve (respuesta sin esa línea, números de documento usados, archivos fuente).
    Solo se aceptan números que correspondan a chunks recuperados, así las fuentes
    siempre son archivos reales del contexto.
    """
    match = USED_DOCS_PATTERN.search(answer)
    if not match:
        return strip_inline_doc_refs(answer), [], []

    body = answer[:match.start()].rstrip()
    numbers = [int(n) for n in re.findall(r"\d+", match.group(1)) if 1 <= int(n) <= len(chunks)]

    sources = []
    for n in numbers:
        source = chunks[n - 1]["source"]
        if source not in sources:
            sources.append(source)

    return strip_inline_doc_refs(body), numbers, sources


def build_context(chunks: list[dict]) -> str:
    """Arma el contexto con el contenido y la fuente de cada chunk."""
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        location = chunk["section"]
        if chunk["subsection"]:
            location += f" > {chunk['subsection']}"
        blocks.append(
            f"[Documento {i}]\n"
            f"Fuente: {chunk['source']}\n"
            f"Título: {chunk['title']}\n"
            f"Sección: {location}\n"
            f"Contenido:\n{chunk['content']}"
        )
    return "\n\n".join(blocks)


def generate_answer(question: str) -> dict:
    """Recupera los chunks más cercanos y genera una respuesta basada solo en ellos.

    Devuelve un diccionario con:
      - question: la pregunta recibida.
      - answer: texto de la respuesta (sin la línea de fuentes).
      - sources: archivos que el LLM indicó haber usado.
      - used_documents: números de los chunks que el LLM indicó haber usado (1 = primero).
      - chunks: los chunks recuperados, con su distancia.
      - orders: pedidos consultados en la base de datos ({número: datos o None si no existe}).
    """
    # 1. Router: si la pregunta menciona pedidos, se consultan por número exacto en la BD.
    order_ids = extract_order_ids(question)
    orders = get_orders(order_ids) if order_ids else {}

    if orders and all(order is None for order in orders.values()):
        # Ningún pedido existe: la respuesta es un hecho de la BD, no hace falta el LLM.
        return {
            "question": question,
            "answer": orders_not_found_message(list(orders)),
            "sources": [ORDERS_SOURCE],
            "used_documents": [],
            "chunks": [],
            "orders": orders,
        }

    # 2. Retrieval de la documentación (siempre: aporta los procedimientos de cada estado).
    chunks = search_similar_chunks(question, top_k=config.TOP_K)
    context = build_context(chunks)

    # 3. Contexto y prompt según el tipo de pregunta.
    user_message = f"Documentación recuperada:\n\n{context}\n\n---\n\n"
    if orders:
        user_message += (
            "Datos de pedidos (consulta en vivo a la base de datos):\n\n"
            f"{build_orders_context(orders)}\n\n---\n\n"
        )
    user_message += f"Pregunta: {question}"
    system_prompt = ORDERS_SYSTEM_PROMPT if orders else SYSTEM_PROMPT

    try:
        response = client.chat(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            think=False,  # qwen3 es un modelo de razonamiento; aquí solo queremos la respuesta final
        )
    except OLLAMA_ERRORS as exc:
        raise LLMUnavailableError("No se pudo generar la respuesta con Ollama") from exc

    answer, used_documents, sources = split_used_documents(
        strip_echoed_labels(response.message.content.strip()), chunks
    )
    if not answer:
        # El modelo solo escribió la línea de fuentes (o nada): nunca devolver un texto vacío.
        answer, used_documents, sources = EMPTY_ANSWER_FALLBACK, [], []
    if orders:
        # Los datos del pedido siempre se consultaron y entregaron al modelo: se citan como fuente.
        sources.insert(0, ORDERS_SOURCE)

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
        "used_documents": used_documents,
        "chunks": chunks,
        "orders": orders,
    }


if __name__ == "__main__":
    # Chat interactivo en la terminal: python -m src.generation
    print("Asistente DataOps (escribe 'salir' o deja vacío para terminar)\n")

    while True:
        question = input("Pregunta: ").strip()
        if not question or question.lower() in ("salir", "exit", "q"):
            break

        result = generate_answer(question)
        print()
        print(result["answer"])
        if result["sources"]:
            print(f"\nFuentes: {', '.join(result['sources'])}")
        print()
