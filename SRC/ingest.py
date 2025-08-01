# rag_demo/src/ingest.py
"""
Módulo de ingestión de PDFs: carga todos los PDFs de la carpeta de datos,
extrae texto por página y detecta el idioma.
"""
import os
from typing import List, Dict
import pdfplumber
from langdetect import detect
import json
import argparse


def load_pdfs(directory: str) -> List[Dict]:
    """
    Carga todos los archivos PDF en `directory`, extrae texto por página y detecta el idioma de cada página.

    Args:
        directory (str): Ruta a la carpeta que contiene los PDFs.

    Returns:
        List[Dict]: Lista de diccionarios con claves:
            - doc_id (str): nombre del archivo sin extensión
            - page (int): número de página (1-indexed)
            - text (str): texto extraído de la página
            - lang (str): código de idioma detectado (e.g. 'es', 'en')
    """
    entries = []
    for filename in os.listdir(directory):
        if not filename.lower().endswith('.pdf'):
            continue
        doc_id = os.path.splitext(filename)[0]
        path = os.path.join(directory, filename)
        with pdfplumber.open(path) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                try:
                    text = page.extract_text() or ""
                except Exception as e:
                    print(f"Error extrayendo texto de {filename} página {i}: {e}")
                    text = ""
                if text.strip():
                    try:
                        lang = detect(text)
                    except Exception:
                        lang = "unknown"
                else:
                    lang = "unknown"
                entries.append({
                    "doc_id": doc_id,
                    "page": i,
                    "text": text,
                    "lang": lang
                })
    return entries

if __name__ == "__main__":

    home = os.path.expanduser("~")

    parser = argparse.ArgumentParser(description="Ingesta de PDFs a JSON de páginas.")
    parser.add_argument(
        "--input_dir",
        type=str,
        default=os.path.join(home, 'ruta', 'a', 'tu', 'carpeta','ArgosRAG', 'Data'),
        help="Ruta a la carpeta que contiene los PDFs"
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=os.path.join(home, 'ruta', 'a', 'tu', 'carpeta','ArgosRAG', 'Output', 'ingested_pages.json'),
        help="Ruta del archivo de salida (JSON)"
    )

    args = parser.parse_args()

    # Ejecutar la carga e ingesta
    data = load_pdfs(args.input_dir)

    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)

    with open(args.output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"Ingesta completada: {len(data)} páginas procesadas.")
    print(f"Archivo generado: {args.output_path}")
