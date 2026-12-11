# -*- coding: utf-8 -*-
"""
config.py —— 全项目唯一配置中心（各模块共享）

所有路径均为【相对项目根目录】的相对路径，保证整文件夹拷贝分发后依旧可用。
"""

import os

# 项目根目录 = 本文件所在目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# 便携 Python 解释器（绿色免安装）
PYTHON_EXE = os.path.join(BASE_DIR, "portable_python", "python.exe")

# 设置文件名（记录用户绑定的 Obsidian 库路径，避免每次手改代码）
VAULT_SETTING_FILE = os.path.join(BASE_DIR, "vault_dir.txt")
# API Key 存储文件（与源码分离，已在 .gitignore 中排除，绝不明文进版本库）
API_KEY_FILE = os.path.join(BASE_DIR, "key.txt")


def _load_api_key():
    """按优先级读取 DeepSeek API Key：
       1) 环境变量 DEEPSEEK_API_KEY（临时覆盖，优先级最高）
       2) 项目根 key.txt（前端「保存到后台」写入，单行明文）
       3) 空串
    """
    env = os.environ.get("DEEPSEEK_API_KEY")
    if env and env.strip():
        return env.strip()
    try:
        if os.path.isfile(API_KEY_FILE):
            with open(API_KEY_FILE, "r", encoding="utf-8") as f:
                v = f.read().strip()
            if v:
                return v
    except Exception:
        pass
    return ""


def _resolve_vault_dir():
    """解析当前绑定的 Obsidian 库目录。优先级：
       1) 环境变量 RAG_VAULT_DIR
       2) 项目根 vault_dir.txt 里记录的一行路径
       3) 默认 <项目根>/vault
    """
    env = os.environ.get("RAG_VAULT_DIR")
    if env and env.strip():
        return os.path.abspath(env.strip())
    if os.path.isfile(VAULT_SETTING_FILE):
        try:
            with open(VAULT_SETTING_FILE, "r", encoding="utf-8") as f:
                p = f.read().strip()
            if p:
                return os.path.abspath(p)
        except Exception:
            pass
    return os.path.join(BASE_DIR, "vault")


class Config:
    # ---------- 模型（全部本地离线） ----------
    EMBED_MODEL_PATH = os.path.join(BASE_DIR, "models", "bge-m3")
    RERANK_MODEL_PATH = os.path.join(BASE_DIR, "models", "bge-reranker-v2-m3")

    # ---------- 本地向量库 ----------
    CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")
    COLLECTION_NAME = "rag_knowledge_base"

    # ---------- 图片 ----------
    IMG_DIR = os.path.join(BASE_DIR, "img")

    # ---------- Obsidian 库（前端「文件选择」的数据源） ----------
    # 默认绑定项目内 vault/ 子目录；可被环境变量或 vault_dir.txt 覆盖。
    VAULT_DIR = _resolve_vault_dir()
    # 扫描库时可选的跳过目录（Obsidian 元数据/回收站等）
    VAULT_SKIP_DIRS = {".obsidian", ".trash", ".git", ".smart-env", ".stversions"}

    # ---------- 运行参数 ----------
    DEVICE_PREFERENCE = "auto"   # auto / cuda / cpu
    BATCH_SIZE = 4               # 8G 显存左右可调大；纯 CPU 建议调小
    MAX_LENGTH = 1024            # BGE-M3 最大长度
    RETRIEVE_TOP_K = 8           # 向量召回数量
    RERANK_TOP_K = 4             # 重排后保留数量

    # ---------- DeepSeek 多模态 LLM（唯一联网环节） ----------
    # AI 总开关：False 时前端不做联网问答，仅保留本地检索 + 重排（完全离线）。
    USE_LLM = os.environ.get("USE_LLM", "1").strip().lower() not in ("0", "false", "no", "off")
    # 优先级：环境变量 DEEPSEEK_API_KEY > 项目根 key.txt > 空串。
    # Key 单独存放在 key.txt（已在 .gitignore 中排除），源码本身永不含密钥，
    # 因此可以安全地把本文件提交到公开仓库。
    DEEPSEEK_API_KEY = _load_api_key()
    DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
    LLM_TEMPERATURE = 0.2
    LLM_MAX_TOKENS = 2048


def ensure_dirs():
    """确保运行期需要的目录存在。"""
    for d in (Config.CHROMA_DIR, Config.IMG_DIR, Config.VAULT_DIR):
        os.makedirs(d, exist_ok=True)


# ======================================================================
# Obsidian 库工具函数（供前端/主流程调用）
# ======================================================================
def set_vault_dir(path):
    """绑定一个新的 Obsidian 库目录并持久化到 vault_dir.txt。返回绝对路径。"""
    p = os.path.abspath(path)
    Config.VAULT_DIR = p
    try:
        with open(VAULT_SETTING_FILE, "w", encoding="utf-8") as f:
            f.write(p)
    except Exception:
        pass
    return p


def is_obsidian_vault(path):
    """判断目录是否是 Obsidian 库（含 .obsidian 隐藏文件夹）。"""
    try:
        return os.path.isdir(os.path.join(path, ".obsidian"))
    except Exception:
        return False


def list_vault_md_files(vault=None):
    """递归列出库内所有 .md / .markdown 文件（跳过 .obsidian/.trash 等），返回绝对路径列表。"""
    vault = vault or Config.VAULT_DIR
    out = []
    if not os.path.isdir(vault):
        return out
    for root, dirs, files in os.walk(vault):
        dirs[:] = [d for d in dirs if d not in Config.VAULT_SKIP_DIRS and not d.startswith(".")]
        for fn in files:
            if fn.startswith("."):
                continue
            if fn.lower().endswith((".md", ".markdown")):
                out.append(os.path.join(root, fn))
    return sorted(out)


# ======================================================================
# DeepSeek API Key 持久化（供前端「保存到后台 / 清除」调用）
# ======================================================================
# 设计要点：Key 只写入项目根的 key.txt（已加入 .gitignore），
# 绝不回写 config.py 源码 —— 源码可以安全公开，也不会因打包成 exe 而失效。
def set_api_key(key):
    """把 DeepSeek API Key 持久化写入项目根 key.txt，并同步内存值。

    - 传空串等价于清除（删除 key.txt）；
    - 环境变量 DEEPSEEK_API_KEY 仍可临时覆盖文件值；
    - 清除时同时弹出当前进程的环境变量，保证当前进程立即失效。
    返回写入后的 key。
    """
    key = (key or "").strip()

    if not key:
        # 清除：删除 key.txt
        try:
            if os.path.isfile(API_KEY_FILE):
                os.remove(API_KEY_FILE)
        except Exception:
            pass
    else:
        try:
            with open(API_KEY_FILE, "w", encoding="utf-8") as f:
                f.write(key + "\n")
            # 尽量收紧权限（Windows 上 chmod 语义有限，失败不影响功能）
            try:
                os.chmod(API_KEY_FILE, 0o600)
            except Exception:
                pass
        except Exception as e:
            raise RuntimeError("无法写入 {}：{}".format(API_KEY_FILE, e))

    # 同步内存，立即生效
    Config.DEEPSEEK_API_KEY = key
    if not key:
        os.environ.pop("DEEPSEEK_API_KEY", None)
    return key


def clear_api_key():
    """清除 key.txt 中保存的 DeepSeek API Key。"""
    return set_api_key("")
