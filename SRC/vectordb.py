# SRC/vectordb.py
"""
Indexa chunks en FAISS usando Ollama bge-m3 vía archivos temporales con fallback.
"""
import os
import json
import argparse
import subprocess
import numpy as np
import faiss
import tempfile

def get_embedding_ollama(model: str, text: str) -> np.ndarray:
    """
    Obtiene embedding usando Ollama; si falla, hace fallback con SentenceTransformer.
    """
    from sentence_transformers import SentenceTransformer

    # Truncar texto para no sobrecargar el CLI
    snippet = text[:2000]
    tmp_path = None

    # Intento con Ollama CLI - COMANDO CORREGIDO
    try:
        with tempfile.NamedTemporaryFile(mode='w+', suffix='.txt', delete=False, encoding='utf-8') as tmp:
            tmp.write(snippet)
            tmp.flush()
            tmp_path = tmp.name
        
        # El comando correcto es 'ollama run' con el flag --embeddings
        # O usar 'curl' para la API REST de Ollama
        result = subprocess.run(
            ["curl", "-X", "POST", "http://localhost:11434/api/embeddings",
             "-H", "Content-Type: application/json",
             "-d", json.dumps({"model": model, "prompt": snippet})],
            capture_output=True, text=True, check=True, timeout=30
        )
        
        response = json.loads(result.stdout)
        if "embedding" in response:
            return np.array(response["embedding"], dtype='float32')
        else:
            raise Exception("No embedding field in response")
            
    except Exception as e:
        print(f" Ollama embedding falló: {e}. Usando fallback local.")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except Exception:
                pass

    # Fallback local con SentenceTransformer - MODELO CORREGIDO
    try:
        st_model = SentenceTransformer('BAAI/bge-small-en-v1.5')
        vec = st_model.encode([snippet])[0]
        return np.array(vec, dtype='float32')
    except Exception as e:
        print(f"Fallback SentenceTransformer también falló: {e}")
        print("Usando embedding aleatorio como último recurso...")
        # Como último recurso, devolver un vector aleatorio de 384 dimensiones (típico para bge-small)
        return np.random.normal(0, 1, 384).astype('float32')


def build_faiss_index(chunks, model_name: str, index_path: str, dim: int):
    """
    Crea o carga un índice FAISS y añade cada embedding.
    """
    # IndexFlatIP para similitud por producto interno (L2 normalizado = coseno)
    if os.path.exists(index_path):
        print(f"Cargando índice existente: {index_path}")
        index = faiss.read_index(index_path)
        # Cargar metadatos existentes
        meta_path = index_path + ".meta.json"
        if os.path.exists(meta_path):
            with open(meta_path, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
        else:
            metadata = []
    else:
        print(f"Creando nuevo índice FAISS con dimensión {dim}")
        index = faiss.IndexFlatIP(dim)
        metadata = []

    print(f"Procesando {len(chunks)} chunks...")
    for i, chunk in enumerate(chunks):
        if i % 10 == 0:
            print(f"   Procesando chunk {i+1}/{len(chunks)}")
            
        emb = get_embedding_ollama(model_name, chunk["text"])
        
        # Asegurar que la dimensión coincide
        if emb.shape[0] != dim:
            print(f"Dimensión inconsistente: esperada {dim}, obtenida {emb.shape[0]}")
            # Truncar o rellenar según sea necesario
            if emb.shape[0] > dim:
                emb = emb[:dim]
            else:
                padded = np.zeros(dim, dtype='float32')
                padded[:emb.shape[0]] = emb
                emb = padded
        
        # Normalizar para similitud coseno
        faiss.normalize_L2(emb.reshape(1, -1))
        index.add(emb.reshape(1, -1))
        
        metadata.append({
            "chunk_id": chunk["chunk_id"],
            "doc_id": chunk["doc_id"],
            "page": chunk["page"]
        })

    # Guardar índice y metadatos
    faiss.write_index(index, index_path)
    with open(index_path + ".meta.json", 'w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    
    print(f"Índice FAISS guardado en {index_path}")
    print(f"Metadatos guardados en {index_path}.meta.json")
    print(f"Total de vectores en el índice: {index.ntotal}")


def search_index(query: str, model_name: str, index_path: str, top_k: int):
    """
    Busca los top_k chunks más similares a la query.
    """
    # Verificar que existe el índice
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"No se encontró el índice en: {index_path}")
    
    meta_path = index_path + ".meta.json"
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"No se encontraron metadatos en: {meta_path}")
    
    # Cargar índice y metadatos
    print(f"Cargando índice: {index_path}")
    index = faiss.read_index(index_path)
    
    with open(meta_path, 'r', encoding='utf-8') as f:
        metadata = json.load(f)
    
    print(f"Índice cargado con {index.ntotal} vectores")

    # Embedding de la query
    print(f"Generando embedding para: '{query[:100]}{'...' if len(query) > 100 else ''}'")
    q_emb = get_embedding_ollama(model_name, query)
    faiss.normalize_L2(q_emb.reshape(1, -1))

    # Búsqueda
    D, I = index.search(q_emb.reshape(1, -1), min(top_k, len(metadata)))
    
    results = []
    for score, idx in zip(D[0], I[0]):
        if idx < len(metadata):  # Verificar que el índice es válido
            meta = metadata[idx]
            results.append({
                "chunk_id": meta["chunk_id"],
                "doc_id": meta["doc_id"],
                "page": meta["page"],
                "score": float(score)
            })
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Indexar y buscar chunks con Ollama bge-m3")

    home = os.path.expanduser("~")
    base = os.path.join(home, 'ruta', 'a', 'tu', 'carpeta', 'ArgosRAG', 'Output')
    default_chunks = os.path.join(base, "chunks.json")
    default_index  = os.path.join(base, "faiss.index")

    parser.add_argument(
        "--chunks", type=str, default=default_chunks,
        help="JSON con chunks (por defecto en Output/chunks.json)"
    )
    parser.add_argument(
        "--model", type=str, default="bge-m3",
        help="Modelo de Ollama para embeddings"
    )
    parser.add_argument(
        "--index", type=str, default=default_index,
        help="Ruta al FAISS index (por defecto en Output/faiss.index)"
    )
    parser.add_argument(
        "--action", choices=["build","search"], default="build",
        help="Acción: 'build' para indexar (por defecto) o 'search'"
    )
    parser.add_argument(
        "--query", type=str,
        help="Texto de consulta para 'search'"
    )
    parser.add_argument(
        "--top_k", type=int, default=5,
        help="Número de resultados a recuperar en 'search'"
    )

    args = parser.parse_args()

    # Verificar existencia de chunks antes de build
    if args.action == "build":
        if not os.path.exists(args.chunks):
            print(f" No se encontró el archivo de chunks: {args.chunks}")
            exit(1)
        # Detectar dimensión
        print("Detectando dimensión del embedding...")
        sample_emb = get_embedding_ollama(args.model, json.load(open(args.chunks))[0]["text"])
        dim = sample_emb.shape[0]
        print(f" Dimensión detectada: {dim}")
        build_faiss_index(
            chunks=json.load(open(args.chunks, 'r', encoding='utf-8')),
            model_name=args.model,
            index_path=args.index,
            dim=dim
        )

    else:  # args.action == "search"
        if not args.query:
            parser.error("Para 'search' debes proporcionar --query")
        results = search_index(
            query=args.query,
            model_name=args.model,
            index_path=args.index,
            top_k=args.top_k
        )
        print(f"\n Top {len(results)} resultados para: '{args.query}'")
        print("=" * 60)
        for i, r in enumerate(results, 1):
            print(f"{i}. Chunk: {r['chunk_id']}")
            print(f"   Doc: {r['doc_id']}, Página: {r['page']}")
            print(f"   Score: {r['score']:.4f}")
            print("-" * 40)