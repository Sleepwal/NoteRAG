import json
import random
from pathlib import Path
from llama_index.core import VectorStoreIndex
from llama_index.core.query_engine import BaseQueryEngine
from llama_index.core.prompts import PromptTemplate
import openai
import config
from history import get_weak_topics
from logger import get_logger

log = get_logger("query")

TOPICS_CACHE_FILE = config.CHROMA_DIR / "topics_cache.json"
MAX_DEDUP_RETRIES = 2
MAX_RECENT_QUESTIONS = 20
_recent_questions: list[str] = []


def _is_duplicate_question(question_text: str) -> bool:
    """检查题目是否与最近生成的题目重复。"""
    question_lower = question_text.lower().strip()
    for recent in _recent_questions:
        recent_lower = recent.lower().strip()
        if question_lower == recent_lower:
            return True
        shorter = min(len(question_lower), len(recent_lower))
        if shorter > 10 and (question_lower in recent_lower or recent_lower in question_lower):
            return True
    return False


def _add_recent_question(question_text: str) -> None:
    """将题目添加到最近题目缓存。"""
    _recent_questions.append(question_text)
    if len(_recent_questions) > MAX_RECENT_QUESTIONS:
        _recent_questions.pop(0)


def create_query_engine(index: VectorStoreIndex) -> BaseQueryEngine:
    """从向量索引创建查询引擎，使用自定义 QA Prompt 和相似度过滤。"""
    from llama_index.core import get_response_synthesizer
    from llama_index.core.postprocessor import SimilarityPostprocessor
    from llama_index.core.retrievers import VectorIndexRetriever

    retriever = VectorIndexRetriever(
        index=index,
        similarity_top_k=config.SIMILARITY_TOP_K,
    )

    node_postprocessors = []
    if config.SIMILARITY_CUTOFF > 0:
        node_postprocessors.append(
            SimilarityPostprocessor(similarity_cutoff=config.SIMILARITY_CUTOFF)
        )

    response_synthesizer = get_response_synthesizer(
        text_qa_template=QA_PROMPT,
    )

    from llama_index.core.query_engine import RetrieverQueryEngine
    query_engine = RetrieverQueryEngine(
        retriever=retriever,
        response_synthesizer=response_synthesizer,
        node_postprocessors=node_postprocessors,
    )
    return query_engine


def create_conversation_chain(index: VectorStoreIndex):
    """创建多轮对话引擎，支持上下文记忆和追问。

    Args:
        index: 向量索引

    Returns:
        CondenseQuestionChatEngine 实例
    """
    from llama_index.core.chat_engine import CondenseQuestionChatEngine
    from llama_index.core.memory import Memory

    query_engine = create_query_engine(index)
    chat_engine = CondenseQuestionChatEngine.from_defaults(
        query_engine=query_engine,
        memory=Memory.from_defaults(
            token_limit=config.CONTEXT_WINDOW - 256,
        ),
        verbose=False,
    )
    return chat_engine


def query_stream(query_engine: BaseQueryEngine, question: str) -> None:
    """执行 RAG 流式查询，逐步输出回答。"""
    if not question.strip():
        print("问题不能为空，请重新输入。")
        return

    try:
        streaming_response = query_engine.query(question)
    except openai.APIConnectionError as e:
        print(f"网络连接失败，无法访问 LLM API: {e}\n请检查网络连接和 API 配置。")
        return
    except openai.RateLimitError as e:
        print(f"API 请求频率超限: {e}\n请稍后重试，或检查 Cloudflare 账户配额。")
        return
    except openai.APIStatusError as e:
        print(f"API 返回错误 (状态码 {e.status_code}): {e}\n请检查 API 配置和账户状态。")
        return
    except ValueError as e:
        print(f"查询解析错误: {e}\n请尝试简化您的问题后重试。")
        return
    except Exception as e:
        print(f"查询出错: {e}")
        return

    print("回答:")
    response_text = ""
    for text in streaming_response.response_gen:
        print(text, end="", flush=True)
        response_text += text
    print()

    source_files = set()
    if streaming_response.source_nodes:
        for node in streaming_response.source_nodes:
            file_name = node.node.metadata.get("file_name", "未知文件")
            source_files.add(file_name)

    if source_files:
        print("\n来源:")
        for f in sorted(source_files):
            print(f"  - {f}")


def query(query_engine: BaseQueryEngine, question: str) -> str:
    """执行 RAG 查询并返回格式化结果（非流式）。"""
    if not question.strip():
        return "问题不能为空，请重新输入。"

    try:
        response = query_engine.query(question)
    except openai.APIConnectionError as e:
        log.error("网络连接失败: %s", e)
        return f"网络连接失败，无法访问 LLM API: {e}\n请检查网络连接和 API 配置。"
    except openai.RateLimitError as e:
        log.warning("API 请求频率超限: %s", e)
        return f"API 请求频率超限: {e}\n请稍后重试，或检查 Cloudflare 账户配额。"
    except openai.APIStatusError as e:
        log.error("API 返回错误 (状态码 %s): %s", e.status_code, e)
        return f"API 返回错误 (状态码 {e.status_code}): {e}\n请检查 API 配置和账户状态。"
    except ValueError as e:
        log.warning("查询解析错误: %s", e)
        return f"查询解析错误: {e}\n请尝试简化您的问题后重试。"
    except Exception as e:
        log.error("查询出错: %s", e)
        return f"查询出错: {e}"

    if not response or str(response).strip() == "Empty Response":
        return "未在笔记中找到与您问题相关的内容，请尝试换个方式提问。"

    result_parts = []
    result_parts.append(f"回答:\n{response.response}")

    source_files = set()
    if response.source_nodes:
        for node in response.source_nodes:
            file_name = node.node.metadata.get("file_name", "未知文件")
            source_files.add(file_name)

    if source_files:
        result_parts.append("\n来源:")
        for f in sorted(source_files):
            result_parts.append(f"  - {f}")

    return "\n".join(result_parts)


def _load_custom_prompt(name: str, default_template: str) -> PromptTemplate:
    """从 prompts 目录加载自定义 Prompt 模板，不存在则使用默认模板。

    Args:
        name: 模板文件名（如 'qa.yaml'）
        default_template: 默认模板字符串

    Returns:
        PromptTemplate 实例
    """
    prompt_file = config.PROMPTS_DIR / name
    if prompt_file.exists():
        try:
            import yaml
            with open(prompt_file, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            if isinstance(data, dict) and "template" in data:
                log.info("从 %s 加载自定义 Prompt: %s", prompt_file, name)
                return PromptTemplate(data["template"])
            elif isinstance(data, str):
                return PromptTemplate(data)
        except Exception as e:
            log.warning("加载自定义 Prompt 失败 (%s): %s，使用默认模板", name, e)
    return PromptTemplate(default_template)


_DEFAULT_QA = (
    "你是一个笔记助手。请仅根据以下笔记内容回答用户的问题。\n"
    "要求：\n"
    "1. 只使用笔记中的信息回答，不要编造内容\n"
    "2. 如果笔记中没有相关信息，明确说明「笔记中未找到相关内容」\n"
    "3. 回答要简洁准确，引用关键信息\n"
    "4. 使用中文回答\n\n"
    "笔记内容：\n{context_str}\n\n"
    "问题：{query_str}\n\n"
    "回答："
)

_DEFAULT_FILL = (
    "你是一位知识测试老师。根据以下笔记内容，生成一个填空题。\n"
    "要求：\n"
    "1. 题目中用 ___ 表示需要填写的部分\n"
    "2. 答案必须是笔记中的原文，简短明确\n"
    "3. 只输出题目，不要输出答案或任何额外说明\n"
    "4. 每次生成不同的题目，避免重复\n\n"
    "笔记内容：\n{context}\n\n"
    "请生成一个填空题："
)

_DEFAULT_CHOICE = (
    "你是一位知识测试老师。根据以下笔记内容，生成一道选择题。\n"
    "要求：\n"
    "1. 题目必须基于笔记中的具体知识点\n"
    "2. 提供四个选项 A/B/C/D，其中只有一个正确答案\n"
    "3. 干扰项应有一定迷惑性但不能模棱两可\n"
    "4. 严格按以下格式输出，不要添加任何其他内容：\n"
    "题目：<问题内容>\n"
    "A. <选项A>\n"
    "B. <选项B>\n"
    "C. <选项C>\n"
    "D. <选项D>\n"
    "答案：<正确选项字母>\n"
    "5. 每次生成不同的题目，避免重复\n\n"
    "笔记内容：\n{context}\n\n"
    "请生成一道选择题："
)

_DEFAULT_JUDGE_Q = (
    "你是一位知识测试老师。根据以下笔记内容，生成一道判断题。\n"
    "要求：\n"
    "1. 陈述一个基于笔记内容的论断，让答题者判断对错\n"
    "2. 论断必须明确可判断，不能模棱两可\n"
    "3. 只输出论断本身，不要输出答案或任何额外说明\n"
    "4. 每次生成不同的题目，避免重复\n\n"
    "笔记内容：\n{context}\n\n"
    "请生成一道判断题："
)

_DEFAULT_JUDGE = (
    "你是一位知识测试老师。请根据笔记内容和标准答案，判断用户的回答是否正确。\n\n"
    "问题：{question}\n\n"
    "笔记中的参考内容：\n{context}\n\n"
    "用户回答：{user_answer}\n\n"
    "请按以下格式回复（不要添加任何其他内容）：\n"
    "- 如果正确，回复：正确\n"
    "- 如果错误，回复：错误。正确答案是：<给出正确答案>\n"
    "- 如果部分正确，回复：部分正确。完整答案是：<给出完整答案>"
)

QA_PROMPT = _load_custom_prompt("qa.yaml", _DEFAULT_QA)
FILL_PROMPT = _load_custom_prompt("fill.yaml", _DEFAULT_FILL)
CHOICE_PROMPT = _load_custom_prompt("choice.yaml", _DEFAULT_CHOICE)
JUDGE_Q_PROMPT = _load_custom_prompt("judge_q.yaml", _DEFAULT_JUDGE_Q)
JUDGE_PROMPT = _load_custom_prompt("judge.yaml", _DEFAULT_JUDGE)

TOPIC_EXTRACT_PROMPT = PromptTemplate(
    "请从以下笔记内容中提取 3-5 个核心知识点或主题关键词。\n"
    "要求：\n"
    "1. 每个主题用简短的中文短语表示\n"
    "2. 主题应覆盖笔记中的不同方面\n"
    "3. 只输出主题列表，每行一个，不要编号，不要额外说明\n\n"
    "笔记内容：\n{context}\n\n"
    "请提取核心主题："
)


def _load_topics_cache() -> list[str] | None:
    """从缓存文件加载主题列表，不存在或损坏时返回 None。"""
    if not TOPICS_CACHE_FILE.exists():
        return None
    try:
        with open(TOPICS_CACHE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list) and len(data) > 0:
            return data
    except (json.JSONDecodeError, OSError):
        pass
    return None


def _save_topics_cache(topics: list[str]) -> None:
    """保存主题列表到缓存文件。"""
    TOPICS_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(TOPICS_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(topics, f, ensure_ascii=False, indent=2)
        log.info("主题缓存已保存 (%d 个主题)", len(topics))
    except OSError as e:
        log.warning("保存主题缓存失败: %s", e)


def invalidate_topics_cache() -> None:
    """清除主题缓存（索引变更时调用）。"""
    if TOPICS_CACHE_FILE.exists():
        try:
            TOPICS_CACHE_FILE.unlink()
            log.info("主题缓存已清除")
        except OSError as e:
            log.warning("清除主题缓存失败: %s", e)


def get_available_topics(index: VectorStoreIndex) -> list[str]:
    """获取可用的出题主题列表。

    Args:
        index: 向量索引

    Returns:
        主题字符串列表
    """
    return extract_topics(index)


def extract_topics(index: VectorStoreIndex, use_cache: bool = True) -> list[str]:
    """从索引中自动提取笔记主题，优先使用缓存。

    Args:
        index: 向量索引
        use_cache: 是否使用缓存

    Returns:
        主题列表
    """
    if use_cache:
        cached = _load_topics_cache()
        if cached is not None:
            log.debug("从缓存加载 %d 个主题", len(cached))
            return cached

    from llama_index.core import Settings

    query_engine = index.as_query_engine(similarity_top_k=3)
    broad_queries = ["核心概念总结", "主要知识点", "重要内容概述"]

    all_topics = []
    for q in broad_queries:
        try:
            response = query_engine.query(q)
            context = str(response)
            if not context or context.strip() == "Empty Response":
                continue

            llm = Settings.llm
            prompt = TOPIC_EXTRACT_PROMPT.format(context=context)
            result = llm.complete(prompt)
            topics = [t.strip() for t in str(result).strip().split("\n") if t.strip()]
            all_topics.extend(topics)
        except Exception as e:
            log.warning("提取主题失败: %s", e)
            continue

    if not all_topics:
        all_topics = ["笔记核心内容"]

    topics = list(dict.fromkeys(all_topics))[:15]
    _save_topics_cache(topics)
    return topics


def _pick_topic(index: VectorStoreIndex) -> str:
    """选择出题主题，优先选择薄弱主题，使用缓存加速。"""
    weak = get_weak_topics()
    if weak and random.random() < 0.7:
        return random.choice(weak)

    topics = extract_topics(index, use_cache=True)
    return random.choice(topics) if topics else "笔记核心内容"


def _get_context_for_topic(index: VectorStoreIndex, topic: str) -> str:
    """根据主题从索引中检索上下文。"""
    query_engine = index.as_query_engine(similarity_top_k=2)
    try:
        response = query_engine.query(topic)
        context = str(response)
        if not context or context.strip() == "Empty Response":
            return ""
        return context
    except Exception as e:
        log.warning("获取主题上下文失败: %s", e)
        return ""


def generate_fill_question(index: VectorStoreIndex, topic: str | None = None) -> tuple[str, str, str, str]:
    """生成填空题。

    Args:
        index: 向量索引
        topic: 指定主题，为 None 时自动选择

    Returns:
        (题目, 参考上下文, 题型标识"fill", 主题)
    """
    from llama_index.core import Settings

    topic = topic or _pick_topic(index)
    context = _get_context_for_topic(index, topic)
    if not context:
        return "笔记内容不足，无法生成题目", "", "fill", topic

    llm = Settings.llm
    prompt = FILL_PROMPT.format(context=context)
    try:
        response = llm.complete(prompt)
        question_text = str(response).strip()
    except Exception as e:
        question_text = f"关于{topic}的填空题（生成失败: {e}）"

    return question_text, context, "fill", topic


def parse_choice_answer(question_text: str) -> str:
    """从选择题文本中提取正确答案字母。

    题目格式为：
    题目：xxx
    A. xxx
    B. xxx
    C. xxx
    D. xxx
    答案：X

    Args:
        question_text: 完整的选择题文本（包含答案行）

    Returns:
        正确答案字母 (A/B/C/D)，解析失败返回空字符串
    """
    import re
    match = re.search(r"答案[：:]\s*([A-Da-d])", question_text)
    if match:
        return match.group(1).upper()
    return ""


def parse_judge_result(result: str) -> bool | None:
    """解析判题结果字符串，判断用户回答是否正确。

    Args:
        result: AI 判题返回的文本

    Returns:
        True=正确, False=错误, None=无法判断
    """
    if not result:
        return None
    text = result.strip().lower()
    correct_patterns = ["正确", "✓", "√", "对的", "yes", "true"]
    wrong_patterns = ["错误", "✗", "×", "不对", "no", "false"]
    for p in wrong_patterns:
        if p in text:
            return False
    for p in correct_patterns:
        if p in text:
            if "部分正确" in text:
                return False
            return True
    return None


def generate_choice_question(index: VectorStoreIndex, topic: str | None = None) -> tuple[str, str, str, str]:
    """生成选择题。

    Args:
        index: 向量索引
        topic: 指定主题，为 None 时自动选择

    Returns:
        (题目, 参考上下文, 题型标识"choice", 主题)
    """
    from llama_index.core import Settings

    topic = topic or _pick_topic(index)
    context = _get_context_for_topic(index, topic)
    if not context:
        return "笔记内容不足，无法生成题目", "", "choice", topic

    llm = Settings.llm
    prompt = CHOICE_PROMPT.format(context=context)
    try:
        response = llm.complete(prompt)
        question_text = str(response).strip()
    except Exception as e:
        question_text = f"关于{topic}的选择题（生成失败: {e}）"

    return question_text, context, "choice", topic


def generate_judge_question(index: VectorStoreIndex, topic: str | None = None) -> tuple[str, str, str, str]:
    """生成判断题。

    Args:
        index: 向量索引
        topic: 指定主题，为 None 时自动选择

    Returns:
        (题目, 参考上下文, 题型标识"judge", 主题)
    """
    from llama_index.core import Settings

    topic = topic or _pick_topic(index)
    context = _get_context_for_topic(index, topic)
    if not context:
        return "笔记内容不足，无法生成题目", "", "judge", topic

    llm = Settings.llm
    prompt = JUDGE_Q_PROMPT.format(context=context)
    try:
        response = llm.complete(prompt)
        question_text = str(response).strip()
    except Exception as e:
        question_text = f"关于{topic}的判断题（生成失败: {e}）"

    return question_text, context, "judge", topic


QUIZ_GENERATORS = {
    "fill": generate_fill_question,
    "choice": generate_choice_question,
    "judge": generate_judge_question,
}


def generate_question(
    index: VectorStoreIndex, quiz_type: str = "mix", topic: str | None = None
) -> tuple[str, str, str, str]:
    """基于笔记内容生成一个测试问题。

    Args:
        index: 向量索引
        quiz_type: 题型 - "fill"填空题, "choice"选择题, "judge"判断题, "mix"混合
        topic: 指定出题主题，为 None 时自动选择

    Returns:
        (问题文本, 参考上下文, 题型标识, 主题) 元组
    """
    if quiz_type == "mix":
        quiz_type = random.choice(["fill", "choice", "judge"])

    generator = QUIZ_GENERATORS.get(quiz_type, generate_fill_question)

    for attempt in range(MAX_DEDUP_RETRIES + 1):
        question_text, context, q_type, used_topic = generator(index, topic=topic)
        if attempt < MAX_DEDUP_RETRIES and _is_duplicate_question(question_text):
            log.debug("题目重复，重新生成 (第 %d 次重试)", attempt + 1)
            continue
        _add_recent_question(question_text)
        return question_text, context, q_type, used_topic

    _add_recent_question(question_text)
    return question_text, context, q_type, used_topic


def generate_review_question(index: VectorStoreIndex) -> tuple[str, str, str, str] | None:
    """从到期复习记录中取题，若无到期题目则返回 None。

    Args:
        index: 向量索引

    Returns:
        (问题文本, 参考上下文, 题型标识, 主题) 元组，或 None
    """
    from history import get_due_reviews

    due = get_due_reviews(limit=1)
    if not due:
        return None

    record = due[0]
    question_text = record.get("question", "")
    q_type = record.get("quiz_type", "fill")
    topic = record.get("topic", "")

    context = _get_context_for_topic(index, topic) if topic else ""
    return question_text, context, q_type, topic


def generate_batch_questions(
    index: VectorStoreIndex, count: int = 5, quiz_type: str = "mix", topic: str | None = None
) -> list[tuple[str, str, str, str]]:
    """批量生成不重复的测试题目。

    Args:
        index: 向量索引
        count: 生成题目数量
        quiz_type: 题型 - "fill"/"choice"/"judge"/"mix"
        topic: 指定出题主题，为 None 时自动选择

    Returns:
        题目列表，每个元素为 (问题文本, 参考上下文, 题型标识, 主题) 元组
    """
    questions = []
    for _ in range(count):
        q_text, context, q_type, used_topic = generate_question(index, quiz_type, topic=topic)
        questions.append((q_text, context, q_type, used_topic))
    return questions


def judge_answer(
    index: VectorStoreIndex,
    question: str,
    user_answer: str,
    context: str,
) -> str:
    """判断用户回答是否正确（非流式）。

    Args:
        index: 向量索引
        question: 测试问题
        user_answer: 用户的回答
        context: 生成问题时的参考上下文

    Returns:
        判题结果字符串
    """
    from llama_index.core import Settings

    if not user_answer.strip():
        return "你没有输入回答。正确答案请参考笔记内容。"

    llm = Settings.llm
    prompt = JUDGE_PROMPT.format(
        question=question,
        context=context,
        user_answer=user_answer,
    )

    try:
        response = llm.complete(prompt)
        return str(response).strip()
    except Exception as e:
        return f"判题出错: {e}\n请检查网络连接和 API 配置。"


def judge_answer_stream(
    index: VectorStoreIndex,
    question: str,
    user_answer: str,
    context: str,
) -> str:
    """流式判断用户回答是否正确，逐步输出结果。

    Args:
        index: 向量索引
        question: 测试问题
        user_answer: 用户的回答
        context: 生成问题时的参考上下文

    Returns:
        完整的判题结果字符串
    """
    from llama_index.core import Settings

    if not user_answer.strip():
        msg = "你没有输入回答。正确答案请参考笔记内容。"
        print(msg)
        return msg

    llm = Settings.llm
    prompt = JUDGE_PROMPT.format(
        question=question,
        context=context,
        user_answer=user_answer,
    )

    try:
        full_text = ""
        for chunk in llm.stream_complete(prompt):
            print(chunk.delta, end="", flush=True)
            full_text += chunk.delta
        print()
        return full_text.strip()
    except Exception as e:
        msg = f"判题出错: {e}\n请检查网络连接和 API 配置。"
        print(msg)
        return msg
