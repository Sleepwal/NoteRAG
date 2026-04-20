from llama_index.core import VectorStoreIndex
from llama_index.core.query_engine import BaseQueryEngine
from llama_index.core.prompts import PromptTemplate
import openai
import config


def create_query_engine(index: VectorStoreIndex) -> BaseQueryEngine:
    """从向量索引创建查询引擎。"""
    query_engine = index.as_query_engine(
        similarity_top_k=config.SIMILARITY_TOP_K,
    )
    return query_engine


def query(query_engine: BaseQueryEngine, question: str) -> str:
    """执行 RAG 查询并返回格式化结果。"""
    if not question.strip():
        return "问题不能为空，请重新输入。"

    try:
        response = query_engine.query(question)
    except openai.APIConnectionError as e:
        return f"网络连接失败，无法访问 LLM API: {e}\n请检查网络连接和 API 配置。"
    except openai.RateLimitError as e:
        return f"API 请求频率超限: {e}\n请稍后重试，或检查 Cloudflare 账户配额。"
    except openai.APIStatusError as e:
        return f"API 返回错误 (状态码 {e.status_code}): {e}\n请检查 API 配置和账户状态。"
    except ValueError as e:
        return f"查询解析错误: {e}\n请尝试简化您的问题后重试。"
    except Exception as e:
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


QUESTION_PROMPT = PromptTemplate(
    "你是一位知识测试老师。根据以下笔记内容，生成一个具体的知识测试问题。\n"
    "要求：\n"
    "1. 问题必须有明确的标准答案，不要出开放性讨论题\n"
    "2. 问题应该基于笔记中的具体知识点\n"
    "3. 只输出问题本身，不要输出答案或任何额外说明\n"
    "4. 不要使用引号包裹问题\n"
    "5. 每次生成不同的问题，避免重复\n\n"
    "笔记内容：\n{context}\n\n"
    "请生成一个测试问题："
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


def generate_question(index: VectorStoreIndex) -> tuple[str, str]:
    """基于笔记内容生成一个测试问题。

    Args:
        index: 向量索引

    Returns:
        (问题文本, 参考上下文) 元组
    """
    from llama_index.core import Settings

    query_engine = index.as_query_engine(similarity_top_k=2)
    topics = [
        "Python基础语法和数据类型",
        "Git版本控制常用命令",
        "Docker容器化核心概念",
        "函数定义和参数",
        "分支管理",
        "Dockerfile编写",
        "控制流语句",
        "Git最佳实践",
        "Docker Compose",
    ]

    import random
    topic = random.choice(topics)

    try:
        topic_response = query_engine.query(topic)
        context = str(topic_response)
        if not context or context.strip() == "Empty Response":
            context = "Python和Git的基础知识"
    except Exception:
        context = "Python和Git的基础知识"

    llm = Settings.llm
    prompt = QUESTION_PROMPT.format(context=context)

    try:
        response = llm.complete(prompt)
        question_text = str(response).strip().strip('"').strip("'")
    except Exception as e:
        question_text = f"请简述笔记中关于{topic}的内容"

    return question_text, context


def judge_answer(
    index: VectorStoreIndex,
    question: str,
    user_answer: str,
    context: str,
) -> str:
    """判断用户回答是否正确。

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
