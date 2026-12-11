# Markdown 离线 RAG 知识库系统

> 完全离线模型 + 便携 Python + 本地向量库 + 前端可视化 + 多模态 AI 问答 的个人知识库 RAG 系统。
> 专为 **考研数学、机械专业课 Markdown 错题 / 笔记** 定制。

## 特性
- ✅ 完全离线运行向量模型（BGE-M3、BGE-Reranker-V2-M3）
- ✅ 便携 Python 绿色免安装，整文件夹拷贝即可运行
- ✅ CPU/GPU 自动兼容（无 N 卡自动切 CPU，功能一致仅速度差异）
- ✅ **Obsidian 库绑定**：把笔记文件夹绑定为 Obsidian 仓库，前端直接选库内 `.md` 入库
- ✅ 图片不进向量噪声 → 图片只进最终多模态 LLM（支持 `![](path)` 与 Obsidian `![[附件]]` 两种写法）
- ✅ 多文档独立 Chunk 切分架构，新增文档无需改主逻辑、无需改前端
- ✅ 本地持久化向量库（ChromaDB），永久保存
- ✅ DeepSeek 多模态图文问答（唯一联网环节，**可一键关闭**，关闭后纯本地离线）

## 目录结构
```
rag_project/
├─ portable_python/       # 绿色便携 Python（预装全部依赖）  ⚠️ 未随仓库分发
├─ models/                # 本地离线模型（bge-m3 / bge-reranker-v2-m3）  ⚠️ 未随仓库分发
├─ img/                   # 错题截图、用户上传图片（自动生成）
├─ vault/                 # ⭐ 绑定的 Obsidian 库（把笔记 .md 放这里，用 Obsidian 打开本文件夹）
├─ chroma_db/             # 自动生成：本地向量数据库
├─ vault_dir.txt          # 自动生成：记录当前绑定的 Obsidian 库路径（可改）
├─ config.py              # 全项目唯一配置中心
├─ chunk_splitter.py      # ① 多文档独立切分层
├─ main.py                # ② 全局唯一主调度入口
├─ vector_pipeline.py     # ③ 向量化/入库/检索/重排/设备自动适配
├─ llm_api.py             # ④ DeepSeek 多模态图文 API 模块
├─ web_ui.py              # Streamlit 前端界面
├─ requirements.txt       # 依赖清单
├─ install_deps.bat       # 仅安装依赖（不下载 Python、不下载模型）
└─ start_app.bat          # 一键启动
```

> ⚠️ **`portable_python/`（约 1.5 GB / 5.9 万文件）与 `models/`（约 4.4 GB）因体积远超 GitHub 限制，未包含在仓库中**，已在 `.gitignore` 内排除。请按下节「从 GitHub 克隆后如何跑起来」自行准备。

## 🚀 从 GitHub 克隆后如何跑起来

> 仓库只含**源码 + 文档 + 测试**（约 100 KB）。`portable_python/` 与 `models/` 因体积原因不在仓库里，需自行准备。

> 🔐 **密钥安全**：DeepSeek Key 保存在项目根 `key.txt`（已被 `.gitignore` 排除），**任何源码文件都不含密钥**，可放心公开。

### 第 1 步：克隆

```powershell
git clone https://github.com/Deeplearn-teach/rag-project.git
cd rag-project
```

### 第 2 步：准备 Python 环境（二选一）

**方式 A —— 用系统 Python（推荐，最简单）**

要求 Python **3.10**（3.9–3.11 也可，`requirements.txt` 中 `numpy<2.0` 对更高版本可能不兼容）。

```powershell
python --version          # 确认是 3.10.x
python -m pip install -r requirements.txt
```

> `requirements.txt` **不含 torch**。请按你的显卡单独安装：

```powershell
# 有 NVIDIA 显卡（CUDA 12.1）
python -m pip install torch --index-url https://download.pytorch.org/whl/cu121

# 无 NVIDIA 显卡（CPU 版，体积小）
python -m pip install torch --index-url https://pypi.org/simple
```

**方式 B —— 用便携 Python**

把一份 `portable_python/`（自带 `python.exe`）放进项目根，然后双击 `install_deps.bat`，脚本会自动装好全部依赖（含按显卡自动选 torch）。

### 第 3 步：下载离线模型 ⭐ 必需

把两个模型放到 `models/` 下，目录名必须完全一致：

```
models/
├─ bge-m3/                  # 嵌入模型（约 2.14 GB）
└─ bge-reranker-v2-m3/      # 重排模型（约 2.14 GB）
```

获取方式（任选）：

**方式 A —— 用 HuggingFace 命令行下载**

```powershell
python -m pip install -U "huggingface_hub[cli]"

# 国内建议先设镜像
$env:HF_ENDPOINT = "https://hf-mirror.com"

huggingface-cli download BAAI/bge-m3 --local-dir models/bge-m3
huggingface-cli download BAAI/bge-reranker-v2-m3 --local-dir models/bge-reranker-v2-m3
```

**方式 B —— 网页手动下载**

- https://huggingface.co/BAAI/bge-m3
- https://huggingface.co/BAAI/bge-reranker-v2-m3

点 **Files and versions**，把 `config.json`、`tokenizer.json`、`tokenizer_config.json`、`special_tokens_map.json`、`sentencepiece.bpe.model`、`pytorch_model.bin`（或 `model.safetensors`）全部下载到对应目录。

> ⚠️ 目录结构必须严格是 `models/bge-m3/...`，不能是 `models/bge-m3/bge-m3/...`（多套一层会导致加载失败）。

### 第 4 步：启动

```powershell
# 用系统 Python
python -m streamlit run web_ui.py

# 或用便携 Python
.\portable_python\python.exe -m streamlit run web_ui.py
```

浏览器打开 **http://127.0.0.1:8501**。

> `start_app.bat` 会优先找 `portable_python\python.exe`，找不到则回退到系统 `python`，所以两种环境都能直接双击启动。

### 第 5 步：填 DeepSeek Key（可选）

- 纯本地检索：**不用填**。侧栏关掉「启用 AI 联网问答」即可完全离线。
- 需要 AI 问答：在侧栏填写 Key，或设环境变量 `DEEPSEEK_API_KEY`。

### 常见问题

| 现象 | 原因与解决 |
|---|---|
| `ImportError: FlagEmbedding` | 依赖没装全，重跑 `pip install -r requirements.txt` |
| `OSError: ... models/bge-m3` | 模型没下载或目录层级不对，检查 `models/bge-m3/config.json` 是否存在 |
| `numpy` 相关报错 | numpy 2.x 不兼容，执行 `pip install "numpy<2.0"` |
| 入库极慢 | 装成了 CPU 版 torch。`python -c "import torch;print(torch.cuda.is_available())"` 应为 `True` |
| 中文乱码 / emoji 报错 | Windows 控制台编码问题，先执行 `chcp 65001`，或设 `PYTHONUTF8=1` |

---

## 🗂️ Obsidian 库绑定（前端「文件选择」数据源）
系统默认把项目内的 **`vault/`** 目录当作 Obsidian 库。用法：

1. 用 **Obsidian → 打开文件夹作为仓库**，选择 `rag_project\vault`（或你已有的库目录）。
2. 正常在里面写笔记、贴图（支持 `![[图片.png]]` 与 `![](attachments/xx.png)`）。
3. 启动前端 → 侧栏「📥 知识文档来源」选 **📂 Obsidian 库（绑定文件夹）** → 勾选笔记 → 「切分并入库」。
4. 主区提问，命中片段与图片一起送 DeepSeek 多模态回答。

**更换绑定的库**（三种任选其一）：
- 前端侧栏「🔗 绑定 / 更换 Obsidian 库」里填路径 → 点「绑定此文件夹」；
- 改项目根 `vault_dir.txt`（写一行绝对路径）；
- 设环境变量 `RAG_VAULT_DIR`（优先级最高）。

> 若目标文件夹还不是 Obsidian 库，侧栏有「在库内新建 .obsidian」一键升级。
> 想换库本质只需三步：把 md 放进目标文件夹 → 前端绑定它 → 「切分并入库」。

## 四大核心模块（严格解耦）
1. **chunk_splitter.py** — 每种文档独立一套 `split_xxx()`；清洗图片噪声；图片路径存 meta；输出统一结构 `{text, meta}`。
2. **main.py** — 接收切分方案 → 调对应切分函数 → 过滤空白 → 输出标准化 chunk。不碰向量/模型/前端/LLM。
3. **vector_pipeline.py** — 离线加载 BGE-M3 / Reranker；自动检测 CUDA；批量入库；召回 + 重排；返回结构化结果。
4. **llm_api.py** — 唯一联网模块；读文本 + 读 meta 图片，图文一起送 DeepSeek 多模态。

## 首次部署（已有 `portable_python/` 与 `models/` 的本机）
1. 确认已放入 `portable_python/` 与 `models/`（bge-m3 / bge-reranker-v2-m3）。
2. 双击 `install_deps.bat` 安装全部依赖。
   - 该脚本**自带 pip 引导**：便携 Python 若缺 pip，会自动下载 `get-pip.py` 装好。
   - 该脚本**自动识别显卡**：检测到 `nvidia-smi` 装 CUDA 12.1 版 torch；否则装 CPU 版 torch（体积小、纯 CPU 可跑）。
3. 填写 DeepSeek Key：改环境变量、`start_app.bat` 里的 `DEEPSEEK_API_KEY`，或启动后在侧栏填写。
   - 侧栏「保存到后台」会把 Key 写入项目根 **`key.txt`**（单行明文，已在 `.gitignore` 中排除），**源码本身永不含密钥**。
   - 侧栏「🤖 DeepSeek 多模态 → 启用 AI 联网问答」**总开关**：关闭后前端只做本地检索 + 重排，完全不联网（纯离线可用）。
   - 也可用环境变量 `USE_LLM=0` 全局关闭。
4. 双击 `start_app.bat` 启动，浏览器会自动打开 http://127.0.0.1:8501

> ℹ️ 测试环境装的是 **CPU 版 torch**，功能完全一致，仅大批量入库较慢。

## 二次分发（给别人用）
完整拷贝整个 `rag_project` 文件夹（**含 `portable_python/` 与 `models/`**），对方无需装 Python / 模型 / 依赖 / 配置环境，直接双击 `start_app.bat`。

> ℹ️ 这与「从 GitHub 克隆」不同：GitHub 仓库只有源码，clone 后需按上文自行准备 Python 与模型；而**整文件夹拷贝**是真正零配置的绿色分发方式。
> ⚠️ 分发前请清空自己的 DeepSeek Key（前端点「清除 Key」，或直接删除项目根 `key.txt`）。

## 扩展开发
- **新增一类文档**：在 `chunk_splitter.py` 新增 `split_xxx()`，在 `SPLIT_FUNC_MAP` 注册一行即可，其他代码零改动。
- **新增功能**：日志统计 / 计费统计 / 批量导入整个 Obsidian 库一键全量入库 / OCR 识图提问 —— 模块解耦，可自由叠加。

## 图片处理黄金规范
1. 图片标签必须从向量化文本中彻底清除（无噪声）
2. 图片路径只保存在 meta
3. 向量检索阶段：纯文本检索，图片不参与
4. AI 回答阶段：图片送入多模态模型看图解题

> 支持两种图片写法：标准 Markdown `![alt](path)` 与 Obsidian 嵌入 `![[附件.png]]`。
> Obsidian 嵌入会在**整个库内按文件名递归解析**附件真实路径（附件夹与笔记不同目录也能找到）。
> 非图片的 `![[某笔记]]` 嵌入不会被当成图片，只保留其标题文字。

## 性能预估
| 场景 | GPU | CPU |
| --- | --- | --- |
| 9000 chunk 入库 | 8–12 分钟 | 30–60 分钟 |
| 日常检索 + 重排 | 0.3–1 秒 | 0.3–1 秒 |
| LLM 生成 | 1–2 秒 | 1–2 秒 |

> 日常问答几乎感知不到 CPU/GPU 差异，只有大批量入库有区别。
