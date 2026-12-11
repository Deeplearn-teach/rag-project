# -*- coding: utf-8 -*-
"""
markdown_utils.py —— 渲染前处理：把 LLM 常见 LaTeX 分隔符统一成 Streamlit 能渲染的 $ / $$

背景：
  Streamlit 的 st.markdown(unsafe_allow_html=False) 只把 $...$ 与 $$...$$ 交给
  KaTeX 渲染；DeepSeek/大多数模型的正文却常写成 \[ ... \]、\( ... \)。
  结果：行内公式变成字面 "[" "["，块级公式也变成 "[ ... ]"，完全没渲染。

本函数把 \[ \] -> $$ $$，\( \) -> $ $（且在代码块 / 行内代码内不处理）。
"""

import re

# 优先把已有的 $$...$$ 与 $...$ 占位保护起来，避免二次改动
_BLOCK_DDLL = re.compile(r"\$\$.+?\$\$", re.S)      # $$ ... $$
_INLINE_DOLLAR = re.compile(r"(?<!\\)\$[^$\n]+?\$")
_FENCE = re.compile(r"(```.*?```|~~~.*?~~~)", re.S)  # 围栏代码块
_INLINE_CODE = re.compile(r"`[^`\n]+?`")             # 行内代码


def fix_latex(text: str) -> str:
    """把 \[..\] / \(..\) 归一化为 $$..$$ / $..$，供 Streamlit 渲染。"""
    if not text:
        return text

    holds = []                      # 占位表：先保护的片段，最后还原
    def _stash(m):
        holds.append(m.group(0))
        return "\x00{}\x00".format(len(holds) - 1)

    # 1) 先保护代码块、行内代码、已有的 $ / $$ 公式
    t = _FENCE.sub(_stash, text)
    t = _INLINE_CODE.sub(_stash, t)
    t = _BLOCK_DDLL.sub(_stash, t)
    t = _INLINE_DOLLAR.sub(_stash, t)

    # 2) 归一化：\[...\] -> $$...$$；\(...\) -> $...$
    t = re.sub(r"\\\[(.+?)\\\]", lambda m: "$$" + m.group(1).strip() + "$$", t, flags=re.S)
    t = re.sub(r"\\\((.+?)\\\)", lambda m: "$" + m.group(1).strip() + "$", t, flags=re.S)
    # 行内公式常写 \( ... \) 但跨多行；已用 re.S 兜住

    # 3) 还原占位
    def _unstash(m):
        return holds[int(m.group(1))]
    t = re.sub(r"\x00(\d+)\x00", _unstash, t)
    return t


if __name__ == "__main__":
    demo = (
        "当 \\((x\\to 0)\\) 时，有等价无穷小：\n\n"
        "\\[\\sin u \\sim u,\\quad \\tan u\\sim u\\]\n\n"
        "因此 \\[\\lim_{x\\to 0}\\frac{\\sin(ax)}{\\tan(bx)}\\]\n\n"
        "代码 `\\[not math\\]` 不动，已有公式 $$a=b$$ 与 $c=d$ 不动。"
    )
    print(fix_latex(demo))
