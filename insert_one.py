"""
逐篇插入文档到 LightRAG
用法: python insert_one.py <索引号>
  索引号对应 missing_docs.txt 中的序号
"""
import os
import re
import sys
import json
import asyncio
import numpy as np
from pathlib import Path

from dotenv import load_dotenv
from lightrag import LightRAG
from lightrag.llm.openai import openai_complete_if_cache
from lightrag.utils import EmbeddingFunc
from sentence_transformers import SentenceTransformer

load_dotenv(Path(__file__).parent / ".env")

WORK_DIR = "./lightrag_workspace"
DATA_DIR = "/Users/boyang/Downloads/巴菲特致股东信"
EMBEDDING_DIM = 1024

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

if DEEPSEEK_API_KEY:
    os.environ.setdefault("OPENAI_API_KEY", DEEPSEEK_API_KEY)

_embedding_model = None
def _get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")
    return _embedding_model

async def llm_model_func(prompt, system_prompt=None, history_messages=[], **kwargs):
    return await openai_complete_if_cache(
        DEEPSEEK_MODEL, prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        api_key=DEEPSEEK_API_KEY,
        base_url=DEEPSEEK_BASE_URL,
        **kwargs,
    )

async def embedding_func(texts):
    model = _get_embedding_model()
    embeddings = model.encode(texts, show_progress_bar=False)
    return np.array(embeddings, dtype=np.float32)

def get_missing_docs():
    """找出所有未索引的文档"""
    base = Path(DATA_DIR)

    # Get stored doc lengths
    stored_path = Path(WORK_DIR) / "kv_store_full_docs.json"
    if stored_path.exists():
        with open(stored_path) as f:
            stored = json.load(f)
        stored_lens = set()
        for v in stored.values():
            if isinstance(v, dict):
                stored_lens.add(len(v.get('content', '').strip()))
    else:
        stored_lens = set()

    missing = []
    for folder in ['伯克希尔股东信', '合伙人信', '特别信件']:
        fp = base / folder
        if not fp.exists():
            continue
        for f in sorted(fp.glob('*.md')):
            text = f.read_text(encoding='utf-8').strip()
            if len(text) < 10:  # skip empty/tiny files
                continue
            if len(text) not in stored_lens:
                missing.append({'file': f, 'name': f.stem, 'folder': folder, 'len': len(text)})
            else:
                stored_lens.discard(len(text))
    return missing

def create_rag():
    return LightRAG(
        working_dir=WORK_DIR,
        llm_model_func=llm_model_func,
        embedding_func=EmbeddingFunc(
            embedding_dim=EMBEDDING_DIM,
            max_token_size=8192,
            func=embedding_func,
        ),
    )

async def insert_one(rag, doc_info):
    await rag.initialize_storages()
    text = doc_info['file'].read_text(encoding='utf-8')
    await rag.ainsert(text)

if __name__ == "__main__":
    missing = get_missing_docs()
    print(f"待处理文档: {len(missing)} 篇\n")

    if len(sys.argv) < 2:
        for i, d in enumerate(missing):
            print(f"  [{i+1:2d}] {d['name']} ({d['folder']}, {d['len']}字)")
        print(f"\n用法: python {sys.argv[0]} <序号>")
        sys.exit(0)

    idx = int(sys.argv[1]) - 1
    if idx < 0 or idx >= len(missing):
        print(f"序号超出范围 (1-{len(missing)})")
        sys.exit(1)

    doc = missing[idx]
    print(f"正在处理 [{idx+1}/{len(missing)}]: {doc['name']} ({doc['folder']}, {doc['len']}字)")

    rag = create_rag()
    try:
        asyncio.run(insert_one(rag, doc))
        print(f"\n✅ 完成: {doc['name']}")
    except Exception as e:
        print(f"\n❌ 失败: {doc['name']} — {e}")
        sys.exit(1)
