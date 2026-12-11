# -*- coding: utf-8 -*-
"""
llm_api.py —— 多模态问答层（四大核心模块之一，唯一联网模块）

功能：
  - 读取重排后的知识库文本
  - 读取 meta 内原图 / 用户新传图片（本地图片自动转 base64 data URL）
  - 图文一起送入 DeepSeek 多模态模型
  - 返回专业解析答案

说明：
  - DeepSeek 官方 chat 接口为纯文本；若配置的模型/网关支持图文（OpenAI 兼容
    content 数组），本模块会自动携带图片；若接口不支持，图片会被忽略并降级为
    纯文本问答，不会报错。
"""

import os
import base64
import mimetypes

from config import Config

# 系统提示词（贴合考研 / 机械专业课场景）
SYSTEM_PROMPT = (
    "你是一位资深考研辅导老师，专精考研数学与机械类专业课（材料力学、机械原理等）。"
    "请严格依据【参考资料】作答，条理清晰、步骤完整、公式规范；"
    "若资料不足以回答，请明确说明，不要编造。"
)


def _guess_mime(path):
    mime, _ = mimetypes.guess_type(path)
    return mime or "image/png"


def _image_to_data_url(path):
    """本地图片 -> data URL；网络图片/已是 data URL 的原样返回。"""
    if not path:
        return None
    path = str(path)
    if path.startswith(("http://", "https://", "data:")):
        return path
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        return "data:{};base64,{}".format(_guess_mime(path), b64)
    except Exception:
        return None


def build_context(sources, max_chars_per_chunk=1200):
    """把重排结果拼成参考资料文本。"""
    blocks = []
    for i, s in enumerate(sources, 1):
        meta = s.get("meta", {}) or {}
        cn = meta.get("doc_name", "")
        bread = meta.get("full_breadcrumb")
        if isinstance(bread, list):
            chapter = " / ".join(
                str(b).lstrip("# ").strip() for b in bread
            )
        else:
            chapter = " | ".join(
                str(meta.get(k, ""))
                for k in ("大章节", "章节", "小节", "知识点")
                if meta.get(k)
            )
        head = "〔资料{}〕{} {}".format(i, cn, ("— " + chapter) if chapter else "")
        text = (s.get("text") or "")[:max_chars_per_chunk]
        blocks.append(head + "\n" + text)
    return "\n\n".join(blocks)


def answer(query, sources, extra_image_paths=None, stream=False, on_token=None):
    """
    多模态问答主入口。
    :param query:              用户问题
    :param sources:            vector_pipeline.search() 的结果列表
    :param extra_image_paths:  用户在前端新上传的图片路径列表
    :param stream:             是否流式
    :param on_token:           流式回调 fn(piece_text)
    :return: 答案字符串
    """
    # 优先环境变量（可临时覆盖），否则用 config.py 里保存的值。
    api_key = os.environ.get("DEEPSEEK_API_KEY", "") or Config.DEEPSEEK_API_KEY
    if not api_key:
        raise RuntimeError("未配置 DEEPSEEK_API_KEY，请在 config.py / 环境变量 / 前端侧栏填写后再试。")

    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=Config.DEEPSEEK_BASE_URL, timeout=120)

    context = build_context(sources)

    # 收集图片（知识库 meta 图片 + 用户新上传）
    img_paths = []
    for s in sources:
        img_paths.extend(s.get("images", []) or [])
    img_paths.extend(extra_image_paths or [])
    data_urls = []
    seen = set()
    for p in img_paths:
        u = _image_to_data_url(p)
        if u and u not in seen:
            seen.add(u)
            data_urls.append(u)

    # 组装提问
    question = "【参考资料】\n{}\n\n【问题】\n{}".format(context, query)

    user_content = [{"type": "text", "text": question}]
    for u in data_urls:
        user_content.append({"type": "image_url", "image_url": {"url": u}})

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]

    # 首选图文请求
    try:
        if stream:
            resp = client.chat.completions.create(
                model=Config.DEEPSEEK_MODEL,
                messages=messages,
                temperature=Config.LLM_TEMPERATURE,
                max_tokens=Config.LLM_MAX_TOKENS,
                stream=True,
            )
            parts = []
            for chunk in resp:
                if not getattr(chunk, "choices", None):
                    continue
                delta = chunk.choices[0].delta
                piece = getattr(delta, "content", None)
                if piece:
                    parts.append(piece)
                    if on_token:
                        on_token(piece)
            return "".join(parts)

        resp = client.chat.completions.create(
            model=Config.DEEPSEEK_MODEL,
            messages=messages,
            temperature=Config.LLM_TEMPERATURE,
            max_tokens=Config.LLM_MAX_TOKENS,
        )
        return resp.choices[0].message.content

    except Exception:
        # 降级：纯文本（接口不支持图文时）
        if data_urls:
            messages[1] = {"role": "user", "content": question}
            resp = client.chat.completions.create(
                model=Config.DEEPSEEK_MODEL,
                messages=messages,
                temperature=Config.LLM_TEMPERATURE,
                max_tokens=Config.LLM_MAX_TOKENS,
            )
            return resp.choices[0].message.content
        raise
