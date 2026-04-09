"""
Level 3: LightRAG — 知识图谱 + 向量检索双层 RAG

LightRAG 核心思路：
  文档 → LLM 自动抽取实体和关系 → 构建知识图谱 + 向量索引
  查询时同时走图谱层和向量层，合并结果

使用方式：
  1. 初始化 + 插入数据：python rag_lightrag.py --init
  2. 查询：python rag_lightrag.py --query "巴菲特怎么看护城河？"
"""

import os
import re
import argparse
import asyncio
import numpy as np
from pathlib import Path

from dotenv import load_dotenv
from lightrag import LightRAG, QueryParam
from lightrag.llm.openai import openai_complete_if_cache
from lightrag.utils import EmbeddingFunc
from sentence_transformers import SentenceTransformer

load_dotenv(Path(__file__).parent / ".env")

# ============================================================
# 配置
# ============================================================
DATA_DIR = "/Users/boyang/Downloads/巴菲特致股东信"
WORK_DIR = "./lightrag_workspace"
EMBEDDING_DIM = 1024  # Qwen3-Embedding-0.6B 的维度

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

# LightRAG 内部部分代码检查 OPENAI_API_KEY 环境变量
# DeepSeek 兼容 OpenAI API，所以用同一个 key
if DEEPSEEK_API_KEY:
    os.environ.setdefault("OPENAI_API_KEY", DEEPSEEK_API_KEY)

# 本地 embedding 模型（不用 API，离线运行）
_embedding_model = None

def _get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")
    return _embedding_model


async def llm_model_func(prompt, system_prompt=None, history_messages=[], **kwargs):
    # DeepSeek 不支持 response_format，移除关键字抽取标记
    # LLM 仍会按 prompt 要求输出 JSON，json_repair 能解析
    kwargs.pop("keyword_extraction", None)
    return await openai_complete_if_cache(
        DEEPSEEK_MODEL,
        prompt,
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


# ============================================================
# 数据加载
# ============================================================
def load_documents(data_dir: str = DATA_DIR) -> list[dict]:
    """加载所有 Markdown 文档"""
    docs = []
    base = Path(data_dir)

    category_map = {
        "伯克希尔股东信": "berkshire",
        "合伙人信": "partnership",
        "特别信件": "special",
    }

    for folder, category in category_map.items():
        folder_path = base / folder
        if not folder_path.exists():
            print(f"⚠️  目录不存在: {folder_path}")
            continue

        for md_file in sorted(folder_path.glob("*.md")):
            name = md_file.stem
            year_match = re.match(r'(\d{4})', name)
            year = int(year_match.group(1)) if year_match else 0

            text = md_file.read_text(encoding="utf-8")
            docs.append({
                "content": text,
                "meta": {
                    "filename": name,
                    "year": year,
                    "category": category,
                },
            })

    return docs


# ============================================================
# 初始化 LightRAG
# ============================================================
def create_rag_instance(work_dir: str = WORK_DIR) -> LightRAG:
    """创建 LightRAG 实例"""
    rag = LightRAG(
        working_dir=work_dir,
        llm_model_func=llm_model_func,
        embedding_func=EmbeddingFunc(
            embedding_dim=EMBEDDING_DIM,
            max_token_size=8192,
            func=embedding_func,
        ),
    )
    return rag


async def insert_all(rag, docs):
    """初始化存储 + 逐篇插入文档"""
    await rag.initialize_storages()

    for i, doc in enumerate(docs):
        print(f"  [{i+1}/{len(docs)}] 插入: {doc['meta']['filename']}")
        try:
            await rag.ainsert(doc["content"])
        except Exception as e:
            print(f"  ⚠️ 失败: {e}")
            continue


def init_and_insert(work_dir: str = WORK_DIR):
    """初始化 LightRAG 并插入所有文档"""
    print("=" * 50)
    print("  LightRAG 初始化 + 数据插入")
    print("=" * 50)

    docs = load_documents()
    print(f"共 {len(docs)} 篇文档")

    rag = create_rag_instance(work_dir)
    print(f"工作目录: {work_dir}")
    print(f"Embedding: 本地 Qwen3-Embedding-0.6B ({EMBEDDING_DIM}维)")
    print(f"LLM: DeepSeek ({DEEPSEEK_MODEL})")

    asyncio.run(insert_all(rag, docs))
    print(f"\n✅ 所有文档已插入！索引保存在: {work_dir}")


def query(question: str, mode: str = "hybrid", work_dir: str = WORK_DIR):
    """查询 LightRAG"""
    rag = create_rag_instance(work_dir)

    async def do_query():
        await rag.initialize_storages()
        result = await rag.aquery(question, param=QueryParam(mode=mode, hl_keywords=[], ll_keywords=[]))
        return result

    answer = asyncio.run(do_query())
    print(f"\n{'='*50}")
    print(f"  问题: {question}")
    print(f"  模式: {mode}")
    print(f"{'='*50}")
    print(answer)
    return answer


# ============================================================
# CLI
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LightRAG for Buffett Letters")
    parser.add_argument("--init", action="store_true", help="初始化并插入数据")
    parser.add_argument("--query", type=str, help="查询问题")
    parser.add_argument("--mode", type=str, default="hybrid",
                        choices=["naive", "local", "global", "hybrid"],
                        help="查询模式")
    args = parser.parse_args()

    if args.init:
        init_and_insert()
    elif args.query:
        query(args.query, mode=args.mode)
    else:
        parser.print_help()
