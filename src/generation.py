import re

from src import config
from src.embeddings import OLLAMA_ERRORS, client
from src.errors import LLMUnavailableError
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
   únicamente en la línea final "Documentos usados"; no las escribas dentro del texto."""

USED_DOCS_PATTERN = re.compile(r"^\s*Documentos usados:\s*(.*)$", re.IGNORECASE | re.MULTILINE)

# Referencias internas que el modelo a veces escribe dentro del texto ("según el documento 2",
# "(Documento 4)"). El usuario no ve esos números, así que se eliminan de la respuesta.
INLINE_DOC_REF_PATTERN = re.compile(
    r"\s*\(\s*documentos?\s+\d+(?:\s*(?:,|y)\s*\d+)*\s*\)"
    r"|,?\s*(?:según|descrito en|detallado en|de acuerdo con|indicado en)\s+(?:el\s+)?documentos?\s+\d+(?:\s*(?:,|y)\s*\d+)*",
    re.IGNORECASE,
)


def strip_inline_doc_refs(text: str) -> str:
    return INLINE_DOC_REF_PATTERN.sub("", text)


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
    """
    chunks = search_similar_chunks(question, top_k=config.TOP_K)
    context = build_context(chunks)

    user_message = (
        f"Documentación recuperada:\n\n{context}\n\n"
        f"---\n\nPregunta: {question}"
    )

    try:
        response = client.chat(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            think=False,  # qwen3 es un modelo de razonamiento; aquí solo queremos la respuesta final
        )
    except OLLAMA_ERRORS as exc:
        raise LLMUnavailableError("No se pudo generar la respuesta con Ollama") from exc

    answer, used_documents, sources = split_used_documents(
        response.message.content.strip(), chunks
    )

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
        "used_documents": used_documents,
        "chunks": chunks,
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
