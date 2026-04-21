# Note RAG - 本地笔记检索增强系统

基于 [LlamaIndex](https://github.com/run-llama/llama_index) 和 [Cloudflare Workers AI](https://developers.cloudflare.com/workers-ai/) 的本地笔记 RAG（Retrieval-Augmented Generation）系统。支持 Markdown/PDF 笔记的向量化存储、语义检索、AI 问答和知识测验。



## 界面

![image-20260421212707853](./assets/image-20260421212707853.png)



![image-20260421213005427](./assets/image-20260421213005427.png)



![image-20260421213029491](./assets/image-20260421213029491.png)



![image-20260421213049649](./assets/image-20260421213049649.png)



## 功能特性

- **多轮对话**：上下文记忆，支持追问和关联查询
- **笔记查询**：自然语言提问，基于笔记内容生成回答，附带来源引用
- **知识测验**：AI 根据笔记自动出题（填空/选择/判断），支持本地判题
- **批量测验**：一次生成多道不重复题目，连续作答后统一评分
- **间隔复习**：基于 SM-2 简化算法的科学复习计划，自动安排到期复习
- **错题本**：记录错题，支持查看和导出
- **笔记浏览**：Web UI 文件列表、内容预览、全文搜索
- **PDF 支持**：支持 .md / .txt / .pdf 三种笔记格式
- **增量索引**：MD5 哈希去重，仅处理变更文件
- **自定义 Prompt**：YAML 格式可配置提示词模板
- **数据导出**：测验记录和错题导出为 CSV
- **题目去重**：自动检测重复题目，重新生成
- **Web UI**：Gradio 网页界面，深色主题，响应式布局
- **Docker 部署**：一键容器化启动

## 系统架构

```
notes/
├── python_basics.md    ─┐
├── git_notes.md         │  loader.py (加载 + 预处理)
├── docker_notes.pdf     │  支持 .md / .txt / .pdf
└── k8s_notes.txt       ─┘
                          │
                     indexer.py (分块 + 向量化 + ChromaDB 持久化)
                          │
                    chroma_db/ (向量存储 + manifest.json MD5增量追踪)
                          │
              ┌───────────┼───────────┐
              ▼           ▼           ▼
         query.py    main.py      web.py
         (RAG 查询)  (CLI)       (Gradio Web)
         (多轮对话)              (笔记浏览)
         (出题/判题)             (批量测验)
              │           │           │
              └─────┬─────┘           │
                    ▼                 ▼
            Cloudflare Workers AI   Gradio UI
            (LLM + Embedding)
```

## 快速开始

### 环境要求

- Python >= 3.12
- [uv](https://docs.astral.sh/uv/) 包管理器
- Cloudflare 账户及 Workers AI API Token

### 安装

```bash
git clone <repo-url>
cd note_rag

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
| `EMBEDDING_MODEL` | Embedding 模型 | `@cf/baai/bge-m3` |
| `CONTEXT_WINDOW` | LLM 上下文窗口 | `8192` |
| `MAX_TOKENS` | 最大生成 token 数 | `1024` |
| `TEMPERATURE` | 生成温度 | `0.7` |
| `CHUNK_SIZE` | 分块大小 | `512` |
| `CHUNK_OVERLAP` | 分块重叠 | `50` |
| `SIMILARITY_TOP_K` | 检索返回数量 | `3` |
| `SIMILARITY_CUTOFF` | 相似度过滤阈值 | `0.5` |
| `CONVERSATION_MEMORY_ROUNDS` | 对话记忆轮数 | `5` |
| `PROMPTS_DIR` | 自定义 Prompt 目录 | `./prompts` |
| `WEB_HOST` | Web 服务地址 | `127.0.0.1` |
| `WEB_PORT` | Web 服务端口 | `7860` |
| `LOG_LEVEL` | 日志级别 | `INFO` |

### 构建索引

将 `.md`、`.txt` 或 `.pdf` 笔记文件放入 `notes/` 目录后构建索引：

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
2. **笔记查询** — 多轮对话，支持追问，输入 reset 重置上下文

#### CLI 直接模式

```bash
# 单次查询
python main.py --query "Python 的 GIL 是什么？"

# 进入测验模式
python main.py --quiz --quiz-type choice

# 批量测验（5道题）
python main.py --quiz --count 5

# 指定主题测验
python main.py --quiz --topic Docker

# 查看测验统计
python main.py --stats

# 查看错题本
python main.py --wrong

# 导出测验记录
python main.py --export quiz_history.csv

# 导出错题
python main.py --export-wrong wrong_answers.csv
```

#### Web UI

```bash
python web.py
```

浏览器访问 http://127.0.0.1:7860 ，包含五个标签页：
- **笔记查询**：多轮对话界面，支持追问
- **知识测验**：出题 → 作答 → 判题流程，支持批量出题
- **笔记浏览**：文件列表、内容预览、全文搜索
- **索引管理**：构建/更新索引
- **测验统计**：答题记录、错题本、待复习题目、CSV 导出

#### Docker 部署

```bash
# 构建并启动
docker-compose up -d

# 或手动构建
docker build -t note-rag .
docker run -p 7860:7860 -v ./notes:/app/notes -v ./index:/app/index --env-file .env note-rag
```

## 项目结构

```
note_rag/
├── config.py          # 环境配置与 LlamaIndex Settings 初始化
├── loader.py          # 笔记加载（.md/.txt/.pdf）、解析与内容预处理
├── indexer.py         # 向量索引构建、ChromaDB 存储、MD5 增量更新
├── query.py           # RAG 查询引擎、多轮对话、题目生成、判题逻辑
├── history.py         # 测验记录持久化、间隔复习调度、CSV 导出
├── logger.py          # 日志模块（控制台 + 文件轮转 + 敏感信息过滤）
├── main.py            # CLI 入口
├── web.py             # Gradio Web UI（深色主题 + 响应式）
├── pyproject.toml     # 项目配置与依赖声明
├── prompts/           # 自定义 Prompt 模板（YAML）
│   └── qa.yaml
├── tests/
│   └── test_modules.py # 单元测试（54 个用例）
├── Dockerfile         # Docker 镜像定义
├── docker-compose.yml # Docker Compose 编排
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

## 自定义 Prompt

在 `prompts/` 目录下创建 YAML 文件可覆盖内置提示词：

| 文件 | 用途 | 可用变量 |
|------|------|---------|
| `qa.yaml` | QA 查询 | `{context_str}`, `{query_str}` |
| `fill.yaml` | 填空题出题 | `{context}` |
| `choice.yaml` | 选择题出题 | `{context}` |
| `judge_q.yaml` | 判断题出题 | `{context}` |
| `judge.yaml` | 判题 | `{question}`, `{context}`, `{user_answer}` |

示例 `qa.yaml`：

```yaml
template: |
  你是一个笔记助手。请仅根据以下笔记内容回答用户的问题。
  笔记内容：
  {context_str}

  问题：{query_str}
  回答：
```

## 测试

```bash
pytest tests/test_modules.py -v
```

覆盖范围：配置解析、笔记加载、历史记录、索引管理、查询解析、题目去重、复习调度、日志模块。

## 技术栈

| 组件 | 技术 |
|------|------|
| RAG 框架 | LlamaIndex Core |
| LLM | Cloudflare Workers AI (@cf/meta/llama-3-8b-instruct) via OpenAI-compatible API |
| Embedding | Cloudflare Workers AI (@cf/baai/bge-m3) |
| 向量数据库 | ChromaDB (持久化, cosine similarity) |
| 包管理器 | uv |
| Web UI | Gradio 6.x (Soft 主题, 响应式) |
| 容器化 | Docker + Docker Compose |
| 测试框架 | pytest |

## License

[GNU General Public License v3.0](LICENSE)
