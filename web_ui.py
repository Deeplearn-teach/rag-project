# -*- coding: utf-8 -*-
"""
web_ui.py —— Streamlit 前端界面（四大核心模块之一）

功能：
  - 侧栏：切分方案选择、上传 MD、入库、向量库状态、清空、DeepSeek Key 填写
  - 主区：提问 -> 本地检索 + 重排 -> DeepSeek 多模态问答 -> 展示答案 + 原图

启动：streamlit run web_ui.py   （或双击 start_app.bat）
"""

import os
import tempfile

import streamlit as st

from config import (
    Config, ensure_dirs, list_vault_md_files, is_obsidian_vault, set_vault_dir,
    set_api_key, clear_api_key,
)
from main import prepare_chunks
from chunk_splitter import list_schemes
from vector_pipeline import VectorStore
from markdown_utils import fix_latex
import llm_api

st.set_page_config(page_title="Markdown 离线 RAG 知识库", page_icon="📚", layout="wide")


# ---------------------- 资源缓存（只初始化一次） ----------------------
@st.cache_resource(show_spinner=False)
def get_store():
    cfg = Config()
    store = VectorStore(cfg, log=lambda *a: None)
    return store


@st.cache_resource(show_spinner="正在加载本地离线模型（BGE-M3 / Reranker）…")
def warmup():
    """预热：加载嵌入 + 重排模型（完全离线）。"""
    store = get_store()
    store.init_models(load_reranker=True)
    store.init_store()
    return True


def _run_ingest(store, scheme_key, files, vault_dir=None):
    """对一组 (显示名, 绝对路径) 文件执行：切分 -> 向量化入库。返回入库总块数。"""
    store.init_models(load_reranker=False)
    total = 0
    for name, path in files:
        with st.spinner("切分 {} …".format(name)):
            chunks = prepare_chunks(path, scheme_key, vault_dir=vault_dir)
        bar = st.progress(0.0, text="向量化入库 {} …".format(name))

        def _cb(done, tot, _bar=bar, _name=name):
            _bar.progress(min(done / max(tot, 1), 1.0), text="{} {}/{}".format(_name, done, tot))

        n = store.add_chunks(chunks, progress=_cb)
        total += n
        bar.progress(1.0, text="{} 完成（{} 块）".format(name, n))
    st.success("✅ 全部完成，本次入库 {} 个 chunk。".format(total))
    return total


def main():
    ensure_dirs()
    store = get_store()

    st.title("📚 Markdown 离线 RAG 知识库系统")
    st.caption("本地离线向量模型 · CPU/GPU 自动适配 · 图片无噪声 · DeepSeek 多模态图文问答")

    # ==================== 侧栏 ====================
    with st.sidebar:
        st.header("⚙️ 控制面板")

        # 切分方案
        schemes = list_schemes()
        scheme_labels = {label: key for key, label in schemes}
        picked_label = st.selectbox("文档切分方案", list(scheme_labels.keys()), index=0)
        scheme_key = scheme_labels[picked_label]

        st.divider()
        st.subheader("📥 知识文档来源")
        source = st.radio(
            "来源",
            ["📂 Obsidian 库（绑定文件夹）", "⬆️ 上传文件"],
            index=0,
            label_visibility="collapsed",
        )

        # ---------- 来源 A：Obsidian 库（绑定文件夹） ----------
        if source.startswith("📂"):
            vault = Config.VAULT_DIR
            if is_obsidian_vault(vault):
                st.success("已绑定 Obsidian 库")
            else:
                st.warning("该文件夹不是 Obsidian 库（缺 .obsidian）。可直接在此建库。")
            st.caption("当前绑定目录：")
            st.code(vault, language=None)

            with st.expander("🔗 绑定 / 更换 Obsidian 库"):
                newp = st.text_input("库文件夹绝对路径", value=vault, key="_vault_input")
                cc1, cc2 = st.columns(2)
                if cc1.button("绑定此文件夹", use_container_width=True):
                    if os.path.isdir(newp):
                        set_vault_dir(newp)
                        st.success("已绑定：{}".format(newp))
                        st.rerun()
                    else:
                        st.error("目录不存在：{}".format(newp))
                if cc2.button("在库内新建 .obsidian", use_container_width=True, help="把普通文件夹升级为 Obsidian 库"):
                    try:
                        os.makedirs(os.path.join(newp, ".obsidian"), exist_ok=True)
                        set_vault_dir(newp)
                        st.success("已设为 Obsidian 库：{}".format(newp))
                        st.rerun()
                    except Exception as e:
                        st.error("创建失败：{}".format(e))

            md_files = list_vault_md_files(vault)
            st.caption("库内 Markdown 文件：{} 个".format(len(md_files)))
            if md_files:
                rel = {os.path.relpath(p, vault): p for p in md_files}
                picked = st.multiselect("选择要入库的文件（可多选）", list(rel.keys()))
                if st.button("🚀 切分并入库（选中文件）", use_container_width=True, type="primary"):
                    if not picked:
                        st.warning("请先选择至少一个文件。")
                    else:
                        try:
                            _run_ingest(store, scheme_key, [(k, rel[k]) for k in picked], vault_dir=vault)
                            st.rerun()
                        except Exception as e:
                            st.error("入库失败：{}".format(e))
            else:
                st.info("库内暂无 .md 文件，把你的笔记放进该文件夹即可。")

        # ---------- 来源 B：直接上传 ----------
        else:
            uploaded = st.file_uploader("上传 .md 文件（可多选）", type=["md", "markdown"], accept_multiple_files=True)
            if st.button("🚀 切分并入库", use_container_width=True, type="primary"):
                if not uploaded:
                    st.warning("请先上传至少一个 .md 文件。")
                else:
                    try:
                        files = []
                        for up in uploaded:
                            tmp_path = os.path.join(tempfile.gettempdir(), up.name)
                            with open(tmp_path, "wb") as f:
                                f.write(up.getbuffer())
                            files.append((up.name, tmp_path))
                        _run_ingest(store, scheme_key, files, vault_dir=None)
                        st.rerun()
                    except Exception as e:
                        st.error("入库失败：{}".format(e))

        st.divider()
        st.subheader("🗄️ 向量库状态")
        try:
            st.metric("已入库 chunk 数", store.count())
        except Exception as e:
            st.write("状态不可用：", e)

        if st.button("🧹 清空向量库", use_container_width=True):
            st.session_state["_confirm_clear"] = True
        if st.session_state.get("_confirm_clear"):
            st.warning("确认清空所有已入库向量？此操作不可恢复。")
            c1, c2 = st.columns(2)
            if c1.button("确认清空", type="primary"):
                store.reset()
                st.session_state["_confirm_clear"] = False
                st.success("已清空。")
                st.rerun()
            if c2.button("取消"):
                st.session_state["_confirm_clear"] = False
                st.rerun()

        st.divider()
        st.subheader("🤖 DeepSeek 多模态")
        llm_on = st.toggle("启用 AI 联网问答",
                           value=st.session_state.get("_use_llm", Config.USE_LLM),
                           help="关闭后仅做本地检索 + 重排，完全不联网（可离线使用）")
        st.session_state["_use_llm"] = llm_on
        Config.USE_LLM = llm_on
        # ---- API Key：默认取后台 config.py 里保存的值 ----
        if "_dk" not in st.session_state:
            st.session_state["_dk"] = Config.DEEPSEEK_API_KEY or ""
        _back = Config.DEEPSEEK_API_KEY or ""            # 后台已保存（config.py）
        _env = os.environ.get("DEEPSEEK_API_KEY", "")     # 环境变量（优先级更高）
        _tip = ("已从后台 config.py 载入" if _back else "后台未保存") + (
            "  |  环境变量已设（临时最高优先级）" if _env else "")
        st.caption("API Key 状态：" + _tip)
        key_input = st.text_input("DeepSeek API Key", type="password",
                                  value=st.session_state.get("_dk", ""),
                                  placeholder="sk-...",
                                  disabled=not llm_on,
                                  help="仅保存在本地 config.py，不联网、不外传。")
        st.session_state["_dk"] = key_input
        if key_input:
            Config.DEEPSEEK_API_KEY = key_input

        _bc1, _bc2 = st.columns(2)
        if _bc1.button("保存到后台", use_container_width=True, disabled=not llm_on,
                       help="把当前输入写入 config.py 持久化，下次启动自动加载"):
            if key_input.strip():
                set_api_key(key_input.strip())
                st.session_state["_dk"] = key_input.strip()
                st.success("已保存到 config.py")
                st.rerun()
            else:
                st.warning("输入框为空，没有可保存的 Key。")
        if _bc2.button("清除 Key", use_container_width=True,
                       help="清除 config.py 中保存的 Key 并清空输入框，同时弹出环境变量"):
            clear_api_key()
            st.session_state["_dk"] = ""
            st.success("已清除后台保存的 Key。")
            st.rerun()
        if llm_on:
            st.caption("模型：{}".format(Config.DEEPSEEK_MODEL))
        else:
            st.caption("AI 已关闭：仅本地检索（离线）")
        st.caption("设备偏好：{}（auto=有 N 卡自动 GPU）".format(Config.DEVICE_PREFERENCE))

    # ==================== 主区 ====================
    warmup()

    st.subheader("💬 知识库问答")
    query = st.text_area("请输入你的问题", height=90,
                         placeholder="例：低碳钢拉伸分为哪几个阶段？")

    up_imgs = st.file_uploader("（可选）附带图片用于看图解题", type=["png", "jpg", "jpeg", "webp", "bmp"],
                              accept_multiple_files=True)

    col_a, col_b, col_c = st.columns([1, 1, 2])
    top_r = col_a.number_input("召回数", 1, 50, Config.RETRIEVE_TOP_K)
    top_k = col_b.number_input("重排保留数", 1, 20, Config.RERANK_TOP_K)

    if st.button("🔍 检索并回答", type="primary"):
        if not query.strip():
            st.warning("请输入问题。")
            st.stop()
        imgs_abs = []
        for uf in (up_imgs or []):
            p = os.path.join(tempfile.gettempdir(), uf.name)
            with open(p, "wb") as f:
                f.write(uf.getbuffer())
            imgs_abs.append(p)

        with st.spinner("本地向量检索 + BGE 重排…"):
            try:
                hits = store.search(query, retrieve_top_k=int(top_r), rerank_top_k=int(top_k))
            except Exception as e:
                st.error("检索失败：{}".format(e))
                st.stop()

        if not hits:
            st.info("向量库为空或无匹配结果，请先导入 Markdown。")
            st.stop()

        st.markdown("### 📄 检索到的知识片段")
        for i, h in enumerate(hits, 1):
            m = h["meta"]
            chap = m.get("full_breadcrumb")
            chap = " / ".join(chap) if isinstance(chap, list) else " | ".join(
                str(m.get(k, "")) for k in ("大章节", "章节", "小节", "知识点") if m.get(k))
            with st.expander("[{}] {} ｜ 召回{:.3f} / 重排{:.3f}".format(
                    i, chap or m.get("doc_name", ""), h.get("retrieve_score", 0), h.get("rerank_score", 0))):
                st.markdown(fix_latex(h["text"]))
                for ip in h.get("images", []):
                    if str(ip).startswith(("http", "data:")) or os.path.isfile(str(ip)):
                        st.image(ip, caption=os.path.basename(str(ip)), width=320)
                        # 图片看不清时，点开原始大图（新标签页，可缩放）
                        try:
                            _mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                                     ".gif": "image/gif", ".webp": "image/webp", ".bmp": "image/bmp"}.get(
                                os.path.splitext(str(ip))[1].lower(), "image/png")
                            import base64 as _b64
                            if os.path.isfile(str(ip)):
                                with open(str(ip), "rb") as _f:
                                    _url = "data:{};base64,{}".format(_mime, _b64.b64encode(_f.read()).decode("ascii"))
                            else:
                                _url = str(ip)
                            st.markdown(
                                '<a href="{u}" target="_blank" rel="noopener" '
                                'style="display:inline-block;margin:2px 0 10px;padding:2px 10px;'
                                'border:1px solid #d0d0d0;border-radius:6px;text-decoration:none;">'
                                '🔍 点此查看大图（可缩放）</a>'.format(u=_url),
                                unsafe_allow_html=True)
                        except Exception:
                            pass

        if st.session_state.get("_use_llm", Config.USE_LLM):
            st.markdown("### 🤖 DeepSeek 回答")
            with st.spinner("调用 DeepSeek 多模态模型…"):
                try:
                    ans = llm_api.answer(query, hits, extra_image_paths=imgs_abs)
                    # 把模型常用的 \[ \] 、\( \) 归一化成 Streamlit 能渲染的 $$ / $
                    st.markdown(fix_latex(ans))
                except Exception as e:
                    st.error("LLM 调用失败：{}".format(e))
        else:
            st.markdown("### 🤖 AI 问答已关闭")
            st.info("当前仅做本地检索（见上方片段）。需要 AI 回答请在侧栏打开「启用 AI 联网问答」。")

    with st.expander("ℹ️ 使用说明 / 架构"):
        st.markdown(
            "- **四层解耦**：`chunk_splitter`（切分） → `main`（调度） → "
            "`vector_pipeline`（向量/重排） → `llm_api`（多模态问答）\n"
            "- **图片黄金规范**：图片标签已从向量文本彻底清除，图片路径只存 meta，"
            "检索纯文本、回答看图。\n"
            "- **CPU/GPU 自动适配**：无 N 卡自动 CPU 兜底，功能一致仅入库较慢。\n"
            "- **扩展文档**：在 `chunk_splitter.SPLIT_FUNC_MAP` 加一行即可，"
            "前端/主逻辑无需改动。"
        )


if __name__ == "__main__":
    main()
