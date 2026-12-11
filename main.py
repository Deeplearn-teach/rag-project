# -*- coding: utf-8 -*-
"""
main.py —— 全局唯一主调度入口（四大核心模块之一）

唯一作用（严格解耦：不碰向量 / 模型 / 前端 / LLM）：
  1. 接收前端选择的「切分方案」
  2. 调用对应切分函数（chunk_splitter）
  3. 过滤空白 chunk
  4. 输出标准化 chunk 列表

对外主函数：prepare_chunks(md_path, scheme_key) -> List[{text, meta}]
"""

from chunk_splitter import SPLIT_FUNC_MAP, list_schemes, run_split


def prepare_chunks(md_path: str, scheme_key: str = "langchain_md", vault_dir: str = None):
    """
    主调度：把一份 MD 变成标准化、可直接入库的 chunk 列表。

    :param md_path:    Markdown 文件路径
    :param scheme_key: 切分方案 key（见 chunk_splitter.SPLIT_FUNC_MAP）
    :param vault_dir:  Obsidian 库根目录（用于解析 ![[图片]] 附件相对路径；可空）
    :return: [{"text": 干净正文, "meta": {...}}, ...]
    """
    if scheme_key not in SPLIT_FUNC_MAP:
        raise KeyError(
            "未知切分方案 '{}'，可选：{}".format(scheme_key, list(SPLIT_FUNC_MAP))
        )

    # 2. 调用对应切分函数
    chunks = run_split(md_path, scheme_key, vault_dir=vault_dir)

    # 3. 过滤空白 chunk（保底，双保险）
    cleaned = []
    for c in chunks:
        if c.get("text") and c["text"].strip():
            cleaned.append({"text": c["text"], "meta": c.get("meta", {})})

    print("[main] 方案='{}' | 原始 {} 块 -> 有效 {} 块".format(
        scheme_key, len(chunks), len(cleaned)))
    return cleaned


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("用法: python main.py <md文件> [方案key]")
        print("可用方案：")
        for k, label in list_schemes():
            print("  - {} : {}".format(k, label))
        sys.exit(0)

    path = sys.argv[1]
    scheme = sys.argv[2] if len(sys.argv) > 2 else "langchain_md"
    result = prepare_chunks(path, scheme)
    for i, c in enumerate(result[:3], 1):
        print("=" * 70)
        print("chunk {}".format(i), c["meta"])
        print(c["text"][:200])
