# Note RAG - 本地笔记检索增强系统

基于 [LlamaIndex](https://github.com/run-llama/llama_index) 和 [Cloudflare Workers AI](https://developers.cloudflare.com/workers-ai/) 的本地笔记 RAG（Retrieval-Augmented Generation）系统。支持 Markdown 笔记的向量化存储、语义检索、AI 问答和知识测验。

## 功能特性

- **笔记查询**：自然语言提问，基于笔记内容生成回答，附带来源引用
- **知识测验**：AI 根据笔记自动出题（填空/选择/判断），支持本地判题
- **增量索引**：仅处理变更文件，避免全量重建开销
- **内容预处理**：自动清洗 Markdown 干扰元素（图片/链接/代码块/表格）
- **主题缓存**：提取并缓存笔记主题，加速出题响应
- **Web UI**：Gradio 网页界面，支持聊天式查询和交互式测验
- **测验统计**：记录答题历史，分析薄弱知识点

## 系统架构

```
notes/
├── python_basics.md    ─┐
├── git_notes.md         │  loader.py (加载 + 预处理)
└── docker_notes.md     ─┘
                          │
                     indexer.py (分块 + 向量化 + ChromaDB 持久化)
                          │
                    chroma_db/ (向量存储 + manifest.json 增量追踪)
                          │
              ┌───────────┼───────────┐
              ▼           ▼           ▼
         query.py    main.py      web.py
         (RAG 查询)  (CLI)       (Gradio Web)
              │           │           │
              └─────┬─────┘           │
                    ▼                 ▼
            Cloudflare Workers AI   Gradio UI
            (LLM + Embedding)
```

## 快速开始

### 环境要求

- Python >= 3.14
- [uv](https://docs.astral.sh/uv/) 包管理器
- Cloudflare 账户及 Workers AI API Token

### 安装

```bash
# 克隆项目
git clone <repo-url>
cd note_rag

# 创建虚拟环境并安装依赖
uv venv
uv pip install -e .
```

### 配置

复制环境变量模板并填入你的 Cloudflare 凭证：

```bash
cp .env.example .env
```

编辑 `.env`：

```env
CF_API_TOKEN=your_cloudflare_api_token_here
CF_ACCOUNT_ID=your_cloudflare_account_id_here
```

可选配置项（使用默认值可跳过）：

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `NOTES_DIR` | 笔记目录路径 | `./notes` |
| `CHROMA_DIR` | 向量存储路径 | `./chroma_db` |
| `LLM_MODEL` | LLM 模型名称 | `@cf/meta/llama-3-8b-instruct` |
| `EMBEDDING_MODEL` | Embedding 模型 | `@cf/baai/bge-small-en-v1.5` |
| `CHUNK_SIZE` | 分块大小 | `512` |
| `CHUNK_OVERLAP` | 分块重叠 | `50` |
| `SIMILARITY_TOP_K` | 检索返回数量 | `3` |
| `SIMILARITY_CUTOFF` | 相似度过滤阈值 | `0.5` |
| `LOG_LEVEL` | 日志级别 | `INFO` |

### 构建索引

将 `.md` 或 `.txt` 笔记文件放入 `notes/` 目录后构建索引：

```bash
# 增量更新（推荐，仅处理变更文件）
python main.py --init

# 全量重建
python main.py --rebuild

# 指定笔记目录
python main.py --init --notes-dir /path/to/notes
```

### 使用方式

#### CLI 交互模式

```bash
python main.py
```

启动后选择模式：
1. **知识测验** — AI 出题，你作答，AI 判题
2. **笔记查询** — 你提问，AI 基于笔记回答

#### CLI 直接模式

```bash
# 单次查询
python main.py --query "Python 的 GIL 是什么？"

# 进入测验模式
python main.py --quiz --quiz-type choice

# 查看测验统计
python main.py --stats
```

#### Web UI

```bash
python web.py
```

浏览器访问 http://127.0.0.1:7860 ，包含四个标签页：
- **笔记查询**：聊天式对话界面
- **知识测验**：出题 → 作答 → 判题流程
- **索引管理**：构建/更新索引
- **测验统计**：查看答题记录和分析

## 项目结构

```
note_rag/
├── config.py          # 环境配置与 LlamaIndex Settings 初始化
├── loader.py          # 笔记加载、Markdown 解析与内容预处理
├── indexer.py         # 向量索引构建、ChromaDB 存储、增量更新
├── query.py           # RAG 查询引擎、题目生成、判题逻辑
├── history.py         # 测验记录持久化与统计分析
├── logger.py          # 日志模块（控制台 + 文件）
├── main.py            # CLI 入口
├── web.py             # Gradio Web UI
├── pyproject.toml     # 项目配置与依赖声明
├── tests/
│   └── test_modules.py # 单元测试（21 个用例）
├── notes/             # 笔记文件存放目录
├── chroma_db/         # ChromaDB 向量存储（自动生成）
└── logs/              # 日志文件（自动生成）
```

## 测验题型

| 类型 | 标识 | 说明 | 特殊处理 |
|------|------|------|---------|
| 填空题 | `fill` | 用 `___` 表示填空位置 | LLM 判题 |
| 选择题 | `choice` | A/B/C/D 四选一 | 本地解析答案字母，无需 LLM |
| 判断题 | `judge` | 陈述论断判断对错 | LLM 判题 |
| 混合 | `mix` | 随机抽取以上三种 | — |

选择题会自动隐藏答案行，用户输入选项字母即可直接判题，跳过 LLM 调用。

## 测试

```bash
pytest tests/test_modules.py -v
```

覆盖范围：配置解析、笔记加载、历史记录、日志模块。

## 技术栈

| 组件 | 技术 |
|------|------|
| RAG 框架 | LlamaIndex Core |
| LLM | Cloudflare Workers AI (@cf/meta/llama-3-8b-instruct) via OpenAI-compatible API |
| Embedding | Cloudflare Workers AI (@cf/baai/bge-small-en-v1.5) |
| 向量数据库 | ChromaDB (持久化, cosine similarity) |
| 包管理器 | uv |
| Web UI | Gradio |
| 测试框架 | pytest |

## License

[GNU General Public License v3.0](LICENSE)
