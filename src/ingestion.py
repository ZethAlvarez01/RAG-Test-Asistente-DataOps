from pathlib import Path

from src import config


def load_documents(docs_dir: Path = config.DOCS_DIR) -> dict[str, str]:
    """Lee todos los archivos .md de la carpeta de documentos: {nombre_archivo: texto}."""
    documents = {}
    for path in sorted(docs_dir.glob("*.md")):
        documents[path.name] = path.read_text(encoding="utf-8")
    return documents


def chunk_documents(documents: dict) -> list[dict]:
    """Divide cada documento en chunks según sus encabezados.

    - '# '   -> título del documento (se guarda como metadato).
    - '## '  -> sección principal.
    - '### ' -> subsección (cada una es su propio chunk).

    El texto bajo un '##' antes de su primer '###' forma un chunk con subsection=None.
    """
    chunks = []

    for filename, text in documents.items():
        title = None
        section = None
        subsection = None
        current_lines = []

        def save_chunk():
            content = "\n".join(current_lines).strip()
            if section and content:
                chunks.append({
                    "source": filename,
                    "title": title,
                    "section": section,
                    "subsection": subsection,
                    "content": content,
                })

        for line in text.splitlines():
            if line.startswith("### "):
                save_chunk()
                subsection = line[4:].strip()
                current_lines = []
            elif line.startswith("## "):
                save_chunk()
                section = line[3:].strip()
                subsection = None
                current_lines = []
            elif line.startswith("# "):
                save_chunk()
                title = line[2:].strip()
                current_lines = []
            elif section:
                current_lines.append(line)

        save_chunk()

    return chunks
