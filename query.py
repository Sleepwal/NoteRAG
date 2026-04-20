import random
from llama_index.core import VectorStoreIndex
from llama_index.core.query_engine import BaseQueryEngine
from llama_index.core.prompts import PromptTemplate
import openai
import config
from history import get_weak_topics
from logger import get_logger

log = get_logger("query")


def create_query_engine(index: VectorStoreIndex) -> BaseQueryEngine:
    """从向量索引创建查询引擎。"""
    query_engine = index.as_query_engine(
        similarity_top_k=config.SIMILARITY_TOP_K,
    )
    return query_engine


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


FILL_PROMPT = PromptTemplate(
    "你是一位知识测试老师。根据以下笔记内容，生成一个填空题。\n"
    "要求：\n"
    "1. 题目中用 ___ 表示需要填写的部分\n"
    "2. 答案必须是笔记中的原文，简短明确\n"
    "3. 只输出题目，不要输出答案或任何额外说明\n"
    "4. 每次生成不同的题目，避免重复\n\n"
    "笔记内容：\n{context}\n\n"
    "请生成一个填空题："
)

CHOICE_PROMPT = PromptTemplate(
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

JUDGE_Q_PROMPT = PromptTemplate(
    "你是一位知识测试老师。根据以下笔记内容，生成一道判断题。\n"
    "要求：\n"
    "1. 陈述一个基于笔记内容的论断，让答题者判断对错\n"
    "2. 论断必须明确可判断，不能模棱两可\n"
    "3. 只输出论断本身，不要输出答案或任何额外说明\n"
    "4. 每次生成不同的题目，避免重复\n\n"
    "笔记内容：\n{context}\n\n"
    "请生成一道判断题："
)

JUDGE_PROMPT = PromptTemplate(
    "你是一位知识测试老师。请根据笔记内容和标准答案，判断用户的回答是否正确。\n\n"
    "问题：{question}\n\n"
    "笔记中的参考内容：\n{context}\n\n"
    "用户回答：{user_answer}\n\n"
    "请按以下格式回复（不要添加任何其他内容）：\n"
    "- 如果正确，回复：正确\n"
    "- 如果错误，回复：错误。正确答案是：<给出正确答案>\n"
    "- 如果部分正确，回复：部分正确。完整答案是：<给出完整答案>"
)

TOPIC_EXTRACT_PROMPT = PromptTemplate(
    "请从以下笔记内容中提取 3-5 个核心知识点或主题关键词。\n"
    "要求：\n"
    "1. 每个主题用简短的中文短语表示\n"
    "2. 主题应覆盖笔记中的不同方面\n"
    "3. 只输出主题列表，每行一个，不要编号，不要额外说明\n\n"
    "笔记内容：\n{context}\n\n"
    "请提取核心主题："
)


def extract_topics(index: VectorStoreIndex) -> list[str]:
    """从索引中自动提取笔记主题。

    Args:
        index: 向量索引

    Returns:
        主题列表
    """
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
        except Exception:
            continue

    if not all_topics:
        all_topics = ["笔记核心内容"]

    return list(dict.fromkeys(all_topics))[:15]


def _pick_topic(index: VectorStoreIndex) -> str:
    """选择出题主题，优先选择薄弱主题。"""
    weak = get_weak_topics()
    if weak and random.random() < 0.7:
        return random.choice(weak)

    topics = extract_topics(index)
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
    except Exception:
        return ""


def generate_fill_question(index: VectorStoreIndex) -> tuple[str, str, str, str]:
    """生成填空题。

    Returns:
        (题目, 参考上下文, 题型标识"fill", 主题)
    """
    from llama_index.core import Settings

    topic = _pick_topic(index)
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


def generate_choice_question(index: VectorStoreIndex) -> tuple[str, str, str, str]:
    """生成选择题。

    Returns:
        (题目, 参考上下文, 题型标识"choice", 主题)
    """
    from llama_index.core import Settings

    topic = _pick_topic(index)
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


def generate_judge_question(index: VectorStoreIndex) -> tuple[str, str, str, str]:
    """生成判断题。

    Returns:
        (题目, 参考上下文, 题型标识"judge", 主题)
    """
    from llama_index.core import Settings

    topic = _pick_topic(index)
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
    index: VectorStoreIndex, quiz_type: str = "mix"
) -> tuple[str, str, str, str]:
    """基于笔记内容生成一个测试问题。

    Args:
        index: 向量索引
        quiz_type: 题型 - "fill"填空题, "choice"选择题, "judge"判断题, "mix"混合

    Returns:
        (问题文本, 参考上下文, 题型标识, 主题) 元组
    """
    if quiz_type == "mix":
        quiz_type = random.choice(["fill", "choice", "judge"])

    generator = QUIZ_GENERATORS.get(quiz_type, generate_fill_question)
    return generator(index)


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
