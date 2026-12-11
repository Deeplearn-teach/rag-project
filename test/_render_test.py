# -*- coding: utf-8 -*-
import os
import sys
# 项目根 = 本文件所在目录（原为硬编码绝对路径，项目换目录后即失效）
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from markdown_utils import fix_latex

llm = "".join([
    "当 ", r"\(x\to 0\)", " 时，有等价无穷小：\n\n",
    r"\[ \sin u \sim u, \quad \tan u \sim u \]", "\n\n",
    "已有公式不应被改：", r"\(a\)", " 与 ", "$$E=mc^2$$", " 与 ", r"\[y=x\]", "\n",
    "行内代码不动：", "`", r"\(x\)", "`", " ；代码块不动：\n```\n", r"\[code\]", "\n```\n",
])

fixed = fix_latex(llm)
with open(os.path.join(ROOT, "_render_test.txt"), "w", encoding="utf-8") as f:
    f.write("=== BEFORE ===\n" + llm + "\n\n=== AFTER ===\n" + fixed)
print("done")
