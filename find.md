# Bug 记录

## Bug #1: RetrieverQueryEngine._retrieve 属性不存在

- **文件**: `query.py:26`
- **错误信息**: `AttributeError: 'RetrieverQueryEngine' object has no attribute '_retrieve'. Did you mean: '_retriever'?`
- **触发场景**: Web UI 笔记查询界面发送问题后，`create_query_engine()` 中 monkey-patch `_retrieve` 方法失败
- **根因**: LlamaIndex 新版本中 `RetrieverQueryEngine` 移除了 `_retrieve` 私有方法，旧代码通过 monkey-patch 覆盖该方法实现相似度过滤已不兼容
- **修复**: 改用 LlamaIndex 官方组件组合方式：
  - `VectorIndexRetriever` 负责检索
  - `SimilarityPostprocessor` 负责相似度过滤
  - `get_response_synthesizer` 负责回答生成
  - `RetrieverQueryEngine` 组合以上组件
- **修复版本**: 0.5.0

## Bug #7: 多轮对话 generator already executing 错误

- **文件**: `web.py:60-67`
- **错误信息**: `查询出错: generator already executing`
- **触发场景**: Web UI 笔记查询界面发送问题后，聊天返回错误信息
- **根因**: `CondenseQuestionChatEngine.stream_chat()` 内部启动后台线程（`write_response_to_history`）消费 `chat_stream` 生成器，同时 `fn_chat_query` 的 `for chat_resp in response.chat_stream` 循环也在消费同一个生成器，Python 生成器不支持并发迭代，导致 `ValueError: generator already executing`
- **修复**: 改用 `chat()` 非流式方法获取完整响应，再以 8 字符分块模拟流式输出给 Gradio，避免生成器并发冲突
- **修复版本**: 0.9.0

## Bug #8: 选择题无法选择答案，Radio 被回调清空

- **文件**: `web.py:128-158, 383-387`
- **错误信息**: 选择题选项点击后立即被清空，评判区域显示"请先选择答案"错误
- **触发场景**: Web UI 知识测验界面生成选择题后，点击 A/B/C/D 选项无法选中
- **根因**: 两个问题叠加：
  1. `choice_radio.change` 的 `outputs` 包含 `choice_radio` 自身，而 `fn_quiz_submit_choice` 返回 `""` 作为第一个输出，将 Radio 的值设为空字符串，清除了用户的选择
  2. `fn_quiz_generate` 更新 Radio 的 `choices` 时也会触发 `change` 事件，此时 `choice=None`，回调返回"请先选择答案"错误
- **修复**:
  - `fn_quiz_submit_choice` 返回值从 3 个改为 2 个（移除第一个用于清空 Radio 的 `""`）
  - `choice_radio.change` 的 `outputs` 从 `[choice_radio, judge_output, quiz_state]` 改为 `[judge_output, quiz_state]`
  - `choice=None` 时静默返回，不显示错误提示
- **修复版本**: 0.9.0

## Bug #6: Web UI 布局左侧空白，内容宽度不足

- **文件**: `web.py:327-335`
- **错误信息**: 无显式报错，但 Web UI 页面左侧出现大片空白，内容区域未占满全宽
- **触发场景**: 启动 Web UI 后，所有标签页内容均偏右，左侧留白
- **根因**: 自定义 CSS 中 `.contain { max-width: 1200px; margin: auto; }` 与 Gradio 内置的主容器类名 `contain` 冲突。Gradio 的 `<main class="contain svelte-zxu34v">` 被该规则命中，导致内容被限制在 1200px 宽度并居中显示
- **修复**:
  - 移除冲突的 `.contain` 规则
  - 改用 `main.contain { max-width: 100% !important; padding: 0 24px !important; }` 精确覆盖 Gradio 主容器宽度
  - `theme` 和 `css` 参数从 `Blocks()` 构造器移至 `launch()` 方法（Gradio 6.0 要求）
- **修复版本**: 0.8.0

## Bug #3: _enrich_metadata 中 file_path 包含 MarkdownReader 分片后缀

- **文件**: `loader.py:79`
- **错误信息**: 无显式报错，但导致 `build_index` 中 manifest 写入时 `_compute_file_md5(filepath)` 因路径不存在而 OSError，manifest 始终为空
- **触发场景**: 全量重建或增量更新后，manifest.json 为 `{}`，导致下次增量更新时所有文件被误判为"已变更"
- **根因**: `_enrich_metadata` 使用 `doc.metadata.get("filename", doc.doc_id)` 获取文件路径，但 MarkdownReader 产生的 `filename` 带有 `_part_N` 后缀（如 `notes\docker_notes.md_part_0`），不是有效的文件系统路径
- **修复**: 新增 `_extract_source_filepath()` 函数，使用 `re.sub(r"_part_\d+$", "", filepath)` 去除分片后缀，提取原始文件路径
- **修复版本**: 0.5.0

## Bug #4: build_index 增量模式下覆盖整个 manifest

- **文件**: `indexer.py:205-213`
- **错误信息**: 无显式报错，但增量更新后 manifest 仅包含当前变更文件的记录，丢失了之前已索引文件的记录
- **触发场景**: 增量更新一个文件后，manifest 中只剩该文件的 MD5，其余文件记录丢失，导致下次增量更新时所有未记录文件被误判为"新增"
- **根因**: `build_index` 在非 rebuild 模式下仍用 `manifest = {}` 初始化，覆盖了已有 manifest 中未变更文件的记录
- **修复**: 非 rebuild 模式下先 `_load_manifest(persist_dir)` 加载已有 manifest，再合并新文件的 MD5
- **修复版本**: 0.5.0

## Bug #5: init_index 增量无变更时未返回，继续执行全量构建

- **文件**: `main.py:27-32`
- **错误信息**: 无显式报错，但 `--init` 在无变更时仍执行全量加载和构建，浪费 API 调用和时间
- **触发场景**: 运行 `python main.py --init`，日志显示"笔记无变更，索引已是最新"后仍继续加载笔记和构建索引
- **根因**: `init_index()` 中 `incremental_update()` 返回 `None`（无变更）时，代码没有 `return`，继续执行了后面的全量构建逻辑
- **修复**: 在 `incremental_update` 返回 `None` 后添加 `return`，输出"笔记无变更"提示
- **修复版本**: 0.5.0

## Bug #2: Gradio Chatbot 数据格式不兼容

- **文件**: `web.py:26-50`
- **错误信息**: `Data incompatible with messages format. Each message should be a dictionary with 'role' and 'content' keys or a ChatMessage object.`
- **触发场景**: Web UI 笔记查询界面发送问题后，Chatbot 组件后处理数据时格式校验失败
- **根因**: Gradio 6.x 的 `Chatbot` 组件默认使用 messages 格式（`{"role": "user/assistant", "content": "..."}`），但代码返回的是旧版元组格式 `[(user, assistant), ...]`
- **修复**:
  - 将 `fn_chat_query` 中 history 追加方式从元组改为字典
  - 复用 `query.py` 中已有的 `query()` 函数获取格式化结果，避免重复拼接逻辑
- **修复版本**: 0.5.0
