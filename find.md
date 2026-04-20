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

## Bug #2: Gradio Chatbot 数据格式不兼容

- **文件**: `web.py:26-50`
- **错误信息**: `Data incompatible with messages format. Each message should be a dictionary with 'role' and 'content' keys or a ChatMessage object.`
- **触发场景**: Web UI 笔记查询界面发送问题后，Chatbot 组件后处理数据时格式校验失败
- **根因**: Gradio 6.x 的 `Chatbot` 组件默认使用 messages 格式（`{"role": "user/assistant", "content": "..."}`），但代码返回的是旧版元组格式 `[(user, assistant), ...]`
- **修复**:
  - 将 `fn_chat_query` 中 history 追加方式从元组改为字典
  - 复用 `query.py` 中已有的 `query()` 函数获取格式化结果，避免重复拼接逻辑
- **修复版本**: 0.5.0
