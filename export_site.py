"""
导出静态网站所需的全部数据。
从 LightRAG 的 KV store 提取实体-信件映射，生成 JSON 给前端使用。
"""

import json
import re
import networkx as nx
from pathlib import Path
from collections import Counter, defaultdict

from translations import ENTITY_ZH

WS = Path("./lightrag_workspace")
OUT = Path("./website")


def load_kv(name):
    with open(WS / f"kv_store_{name}.json") as f:
        return json.load(f)


def parse_letter_title(summary):
    """从 content_summary 提取年份和标题"""
    if not summary:
        return None, None
    summary = summary.strip()
    # 第一行通常是 "# 1965 巴菲特致股东信" 之类
    first_line = summary.split("\n")[0].strip().lstrip("#").strip()
    year_match = re.search(r"(\d{4})", first_line)
    year = int(year_match.group(1)) if year_match else 0
    return year, first_line


def categorize_letter(title, file_path=""):
    """根据标题或路径分类信件"""
    if "合伙" in title or "partnership" in file_path.lower():
        return "partnership"
    elif "特别" in title or "感恩节" in title or "回顾" in title or "思考" in title:
        return "special"
    else:
        return "berkshire"


def export_site():
    print("加载 LightRAG 数据...")

    doc_status = load_kv("doc_status")
    full_docs = load_kv("full_docs")
    full_entities = load_kv("full_entities")
    entity_chunks = load_kv("entity_chunks")

    # 加载图谱获取实体类型和关系
    G = nx.read_graphml(WS / "graph_chunk_entity_relation.graphml")
    entity_types = {nid: d.get("entity_type", "unknown") for nid, d in G.nodes(data=True)}

    print(f"  文档: {len(doc_status)}")
    print(f"  实体: {len(entity_chunks)}")

    # ==========================================
    # 1. 构建信件数据
    # ==========================================
    letters = []
    doc_id_map = {}  # doc_id -> letter index

    for doc_id, info in doc_status.items():
        if info.get("status") != "processed":
            continue
        summary = info.get("content_summary", "")
        year, title = parse_letter_title(summary)
        if not title:
            continue

        category = categorize_letter(title, info.get("file_path", ""))

        # 该信件包含的实体
        entity_names = []
        if doc_id in full_entities:
            entity_names = full_entities[doc_id].get("entity_names", [])

        letter = {
            "id": len(letters),
            "doc_id": doc_id,
            "year": year,
            "title": title,
            "category": category,
            "length": info.get("content_length", 0),
            "entity_count": len(entity_names),
            "content": full_docs.get(doc_id, {}).get("content", ""),
        }
        doc_id_map[doc_id] = letter["id"]
        letters.append(letter)

    letters.sort(key=lambda l: l["year"])

    # 重建 id（排序后）
    for i, l in enumerate(letters):
        doc_id_map[l["doc_id"]] = i
        l["id"] = i

    print(f"  有效信件: {len(letters)}")

    # ==========================================
    # 2. 构建实体数据（按类型分组）
    # ==========================================
    # 统计每个实体出现在多少封信里
    entity_letter_map = defaultdict(set)  # entity_name -> set of letter ids

    for doc_id, info in full_entities.items():
        if doc_id not in doc_id_map:
            continue
        letter_id = doc_id_map[doc_id]
        for name in info.get("entity_names", []):
            entity_letter_map[name].add(letter_id)

    # 按类型分组，只保留有信件关联的实体
    type_names = {
        "person": "人物",
        "organization": "公司",
        "concept": "概念",
        "event": "事件",
        "location": "地点",
    }

    # 筛选有意义的实体（出现在 >= 2 封信里）
    # Step 1: 收集所有符合条件的原始实体，建立 raw_name -> display_name 映射
    raw_to_display = {}  # raw_name -> 翻译后的中文名
    raw_to_letter_ids = {}  # raw_name -> set of letter ids
    raw_to_type = {}  # raw_name -> entity type

    for name, letter_ids in entity_letter_map.items():
        if len(letter_ids) < 2:
            continue
        etype = entity_types.get(name, "unknown")
        if etype not in ("person", "organization", "concept", "event", "location"):
            continue
        raw_to_display[name] = ENTITY_ZH.get(name, name)
        raw_to_letter_ids[name] = letter_ids
        raw_to_type[name] = etype

    # Step 2: 按 display_name 分组，合并同名实体
    display_groups = defaultdict(list)  # display_name -> [raw_names]
    for raw_name, display in raw_to_display.items():
        display_groups[display].append(raw_name)

    entities = []
    for display_name, raw_names in display_groups.items():
        all_letter_ids = set()
        for rn in raw_names:
            all_letter_ids.update(raw_to_letter_ids[rn])
        etype = raw_to_type[raw_names[0]]
        entities.append({
            "id": len(entities),
            "name": display_name,
            "type": etype,
            "type_zh": type_names.get(etype, etype),
            "letter_count": len(all_letter_ids),
            "letter_ids": sorted(all_letter_ids),
        })

    # Step 3: 按 letter_count 降序排序，分配最终 id
    entities.sort(key=lambda e: e["letter_count"], reverse=True)
    display_to_final_id = {}  # display_name -> final id
    for i, e in enumerate(entities):
        e["id"] = i
        display_to_final_id[e["name"]] = i

    # Step 4: 建立 raw_name -> final_id 映射（用于关系查询）
    entity_name_to_id = {}
    for raw_name, display in raw_to_display.items():
        fid = display_to_final_id.get(display)
        if fid is not None:
            entity_name_to_id[raw_name] = fid

    print(f"  有效实体（>=2封信）: {len(entities)}")
    type_dist = Counter(e["type"] for e in entities)
    for t, c in type_dist.most_common():
        print(f"    {type_names.get(t, t)}: {c}")

    # ==========================================
    # 3. 构建信件→实体关联
    # ==========================================
    for letter in letters:
        letter["entity_ids"] = []

    for entity in entities:
        for lid in entity["letter_ids"]:
            letters[lid]["entity_ids"].append(entity["id"])

    # ==========================================
    # 4. 构建实体间关系（取重要关系）
    # ==========================================
    relationships = []
    for u, v, data in G.edges(data=True):
        uid = entity_name_to_id.get(u)
        vid = entity_name_to_id.get(v)
        if uid is None or vid is None:
            continue
        keywords = data.get("keywords", "")
        main_kw = keywords.split(",")[0].strip() if keywords else ""
        relationships.append({
            "source": uid,
            "target": vid,
            "type": main_kw,
            "weight": float(data.get("weight", 1)),
        })

    # 按权重降序，取 top 关系
    relationships.sort(key=lambda r: r["weight"], reverse=True)

    print(f"  实体间关系: {len(relationships)}")

    # ==========================================
    # 5. 汇总统计
    # ==========================================
    category_counts = Counter(l["category"] for l in letters)
    category_names = {"berkshire": "伯克希尔股东信", "partnership": "合伙人信", "special": "特别信件"}

    meta = {
        "total_letters": len(letters),
        "total_entities": len(entities),
        "total_relationships": len(relationships),
        "total_links": sum(e["letter_count"] for e in entities),
        "letter_categories": {category_names.get(k, k): v for k, v in category_counts.items()},
        "entity_types": {type_names.get(t, t): c for t, c in type_dist.most_common()},
        "year_range": f"{min(l['year'] for l in letters)}–{max(l['year'] for l in letters)}",
    }

    # ==========================================
    # 6. 输出
    # ==========================================
    output = {
        "meta": meta,
        "letters": letters,
        "entities": entities,
        "relationships": relationships[:3000],  # 限制关系数量
    }

    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / "site_data.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, separators=(",", ":"))

    size_mb = out_path.stat().st_size / 1024 / 1024
    print(f"\n导出完成: {out_path} ({size_mb:.1f} MB)")
    print(f"  信件: {meta['total_letters']}")
    print(f"  实体: {meta['total_entities']}")
    print(f"  关系: {len(output['relationships'])}")
    print(f"  交叉链接: {meta['total_links']}")


if __name__ == "__main__":
    export_site()
