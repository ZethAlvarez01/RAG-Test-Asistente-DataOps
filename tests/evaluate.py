import json
import re
import sys
import unicodedata
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.config import EMBEDDING_MODEL, TOP_K  # noqa: E402
from src.generation import CHAT_MODEL, generate_answer  # noqa: E402

CASES_FILE = Path(__file__).resolve().parent / "evaluation_cases.json"
REPORT_FILE = Path(__file__).resolve().parent / "evaluation_report.json"
K = TOP_K  # mismo top_k que usa generate_answer()


def load_cases() -> list[dict]:
    with open(CASES_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def chunk_id(chunk: dict) -> tuple:
    """Identificador de un chunk: (documento, sección, subsección)."""
    return (chunk["source"], chunk["section"], chunk.get("subsection"))


def format_chunk_id(chunk: dict) -> str:
    source, section, subsection = chunk_id(chunk)
    location = f"{section} > {subsection}" if subsection else section
    return f"{source} | {location}"


def recall_at_k(retrieved: list[dict], expected: list[dict], k: int) -> float | None:
    """Proporción de chunks esperados que aparecen entre los primeros k recuperados.

    Devuelve None si no hay chunks esperados (no aplica, p. ej. casos de abstención).
    """
    if not expected:
        return None

    retrieved_ids = {chunk_id(c) for c in retrieved[:k]}
    expected_ids = {chunk_id(c) for c in expected}
    found = expected_ids & retrieved_ids
    return len(found) / len(expected_ids)


def format_recall(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.0%}"


def normalize(text: str) -> str:
    """Minúsculas, sin acentos y con espacios simples, para comparar expresiones equivalentes."""
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", text)


def evaluate_answer(answer: str, expected_facts: list[dict]) -> dict:
    """Comprueba qué hechos esperados aparecen en la respuesta (evaluación determinista).

    Cada hecho tiene una lista de patrones (regex) equivalentes; basta con que uno coincida.
    Devuelve el resultado de cada hecho y la proporción de hechos cubiertos.

    Limitación: solo detecta las formas de expresión previstas en los patrones,
    no paráfrasis arbitrarias (eso lo cubrirá la evaluación semántica).
    """
    normalized = normalize(answer)
    results = []

    for fact in expected_facts:
        matched = None
        for pattern in fact["patterns"]:
            match = re.search(pattern, normalized)
            if match:
                matched = match.group(0)
                break
        results.append({
            "fact": fact["fact"],
            "supported": matched is not None,
            "evidence": matched,
        })

    score = sum(r["supported"] for r in results) / len(results) if results else None
    return {"facts": results, "score": score}


def print_result(index: int, total: int, result: dict) -> None:
    expected_ids = {chunk_id(c) for c in result["case"]["expected_chunks"]}

    print(f"Test {index}/{total}")
    print(f"Pregunta: {result['question']}")
    print(f"Chunks recuperados (top {K}):")
    for i, chunk in enumerate(result["chunks"][:K], start=1):
        mark = "✓" if chunk_id(chunk) in expected_ids else " "
        print(f"  {mark} {i}. [{chunk['distance']:.4f}] {format_chunk_id(chunk)}")

    if expected_ids:
        print("Chunks esperados:")
        for chunk in result["case"]["expected_chunks"]:
            print(f"    - {format_chunk_id(chunk)}")
    else:
        print("Chunks esperados: ninguno (caso de abstención)")

    print(f"Recall@{K}: {format_recall(result['recall'])}")
    print(f"Respuesta: {result['answer']}")
    print(f"Fuentes: {', '.join(result['sources']) if result['sources'] else '(ninguna)'}")

    correctness = result["correctness"]
    print("Hechos esperados:")
    for fact in correctness["facts"]:
        mark = "✓" if fact["supported"] else "✗"
        evidence = f'  ("{fact["evidence"]}")' if fact["evidence"] else ""
        print(f"  {mark} {fact['fact']}{evidence}")
    print(f"Answer Correctness: {format_recall(correctness['score'])}")
    print()


ABSTENTION_PATTERNS = [
    r"no encontre informacion",
    r"no (se )?especifica",
    r"no (esta|aparece|se encuentra) documentad",
    r"no (hay|existe|contiene) informacion",
    r"no se menciona",
]


def detect_abstention(answer: str, sources: list[str]) -> bool:
    """El modelo se abstuvo si dice que no hay información y no cita ninguna fuente."""
    normalized = normalize(answer)
    says_no_info = any(re.search(p, normalized) for p in ABSTENTION_PATTERNS)
    return says_no_info and not sources


def mean(values: list[float | None]) -> float | None:
    """Promedio ignorando los None (casos N/A)."""
    measured = [v for v in values if v is not None]
    return sum(measured) / len(measured) if measured else None


def build_report(results: list[dict]) -> dict:
    """Arma el reporte con el resumen general y el detalle de cada prueba."""
    abstention_cases = [r for r in results if r["case"]["should_abstain"]]

    tests = []
    for r in results:
        case, facts = r["case"], r["correctness"]["facts"]
        tests.append({
            "id": case["id"],
            "name": case["name"],
            "question": r["question"],
            "should_abstain": case["should_abstain"],
            "abstained": r["abstained"],
            "recall_at_5": r["recall"],
            "answer_score": r["correctness"]["score"],
            "expected_facts": [f["fact"] for f in facts],
            "matched_facts": [
                {"fact": f["fact"], "evidence": f["evidence"]} for f in facts if f["supported"]
            ],
            "answer": r["answer"],
            "sources": r["sources"],
            "expected_sources": case["expected_sources"],
            "retrieved_chunks": [
                {**dict(zip(("source", "section", "subsection"), chunk_id(c))),
                 "distance": round(c["distance"], 4)}
                for c in r["chunks"][:K]
            ],
        })

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": {"chat_model": CHAT_MODEL, "embedding_model": EMBEDDING_MODEL, "top_k": K},
        "summary": {
            "tests_executed": len(results),
            "recall_at_5": mean([r["recall"] for r in results]),
            "recall_cases": sum(r["recall"] is not None for r in results),
            "answer_score": mean([r["correctness"]["score"] for r in results]),
            "abstention_accuracy": mean(
                [float(r["abstained"]) for r in abstention_cases]
            ),
            "abstention_cases": len(abstention_cases),
        },
        "tests": tests,
    }


def save_report(report: dict) -> None:
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


def print_report(report: dict, total_cases: int) -> None:
    summary = report["summary"]

    print("=" * 50)
    print("RAG Evaluation Report")
    print("=" * 50)
    print(f"Tests:        {summary['tests_executed']}/{total_cases}")
    print(f"Recall@{K}:     {format_recall(summary['recall_at_5'])}"
          f"  (promedio de {summary['recall_cases']} casos, sin N/A)")
    print(f"Answer Score: {format_recall(summary['answer_score'])}"
          f"  (cobertura de hechos, no precisión semántica)")
    print(f"Abstención:   {format_recall(summary['abstention_accuracy'])}"
          f"  ({summary['abstention_cases']} caso(s) sin información documentada)")
    print()
    print(f"  {'Caso':<22} {f'Recall@{K}':>9} {'Answer':>8}   Abstención")
    for t in report["tests"]:
        if t["should_abstain"]:
            abstention = "correcta" if t["abstained"] else "INCORRECTA (debió abstenerse)"
        elif t["abstained"]:
            abstention = "INCORRECTA (no debió abstenerse)"
        else:
            abstention = "-"
        print(f"  {t['name']:<22} {format_recall(t['recall_at_5']):>9} "
              f"{format_recall(t['answer_score']):>8}   {abstention}")
    print()
    print(f"Reporte guardado en: {REPORT_FILE}")


def run_evaluation() -> dict:
    """Ejecuta cada caso de evaluation_cases.json, guarda el reporte y lo devuelve."""
    cases = load_cases()
    total = len(cases)
    results = []

    print("=== RAG EVALUATION ===\n")

    for index, case in enumerate(cases, start=1):
        result = generate_answer(case["question"])
        result = {
            "case": case,
            **result,
            "recall": recall_at_k(result["chunks"], case["expected_chunks"], K),
            "correctness": evaluate_answer(result["answer"], case["expected_facts"]),
            "abstained": detect_abstention(result["answer"], result["sources"]),
        }
        results.append(result)
        print_result(index, total, result)

    report = build_report(results)
    save_report(report)
    print_report(report, total)
    return report


if __name__ == "__main__":
    run_evaluation()
