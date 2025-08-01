# rag_demo/src/chunk.py
"""
Módulo de chunking: divide cada página de texto en fragmentos token-aware
con tamaño y solape configurables.
"""
import os
from typing import List, Dict
import tiktoken
import json
import argparse


def chunk_entries(
    entries: List[Dict],
    chunk_size: int = 800,
    chunk_overlap: int = 100,
    encoding_name: str = "cl100k_base"
) -> List[Dict]:
    """
    Convierte cada entrada de página en múltiples chunks basados en tokens.

    Args:
        entries (List[Dict]): Lista de entradas con keys doc_id, page, text, lang.
        chunk_size (int): Número máximo de tokens por chunk.
        chunk_overlap (int): Tokens de solape entre chunks.
        encoding_name (str): Nombre del encoding de tiktoken a usar.

    Returns:
        List[Dict]: Lista de chunks con metadatos:
            - doc_id, page, lang
            - chunk_id (str): identificación única (doc_page_idx)
            - text (str): contenido del chunk
            - token_start, token_end (int): índices de tokens en el documento
    """
    encoder = tiktoken.get_encoding(encoding_name)
    all_chunks = []
    for entry in entries:
        tokens = encoder.encode(entry.get("text", ""))
        n_tokens = len(tokens)
        start = 0
        idx = 0
        while start < n_tokens:
            end = min(start + chunk_size, n_tokens)
            chunk_tokens = tokens[start:end]
            chunk_text = encoder.decode(chunk_tokens)
            chunk = {
                "doc_id": entry.get("doc_id"),
                "page": entry.get("page"),
                "lang": entry.get("lang", "unknown"),
                "chunk_id": f"{entry.get('doc_id')}_p{entry.get('page')}_c{idx}",
                "text": chunk_text,
                "token_start": start,
                "token_end": end
            }
            all_chunks.append(chunk)
            idx += 1
            start += chunk_size - chunk_overlap
    return all_chunks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chunking de texto por tokens de páginas ingested_pages.json.")
    home = os.path.expanduser('~')
    default_input = os.path.join(home, 'ruta', 'a', 'tu', 'carpeta', 'ArgosRAG', 'Output', 'ingested_pages.json')
    default_output = os.path.join(home, 'ruta', 'a', 'tu', 'carpeta', 'ArgosRAG', 'Output', 'chunks.json')
    parser.add_argument(
        "--input", type=str, default=default_input,
        help="Ruta al JSON de páginas ingested (ingested_pages.json)"
    )
    parser.add_argument(
        "--output", type=str, default=default_output,
        help="Ruta al JSON de salida con chunks (chunks.json)"
    )
    parser.add_argument(
        "--chunk_size", type=int, default=800,
        help="Número de tokens por chunk"
    )
    parser.add_argument(
        "--chunk_overlap", type=int, default=100,
        help="Tokens de solape"
    )
    args = parser.parse_args()

    # Cargar páginas ingested
    with open(args.input, 'r', encoding='utf-8') as f:
        pages = json.load(f)

    # Generar chunks
    chunks = chunk_entries(pages, args.chunk_size, args.chunk_overlap)

    # Guardar
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    print(f"Chunking completado: {len(chunks)} fragments generados y guardados en {args.output}.")