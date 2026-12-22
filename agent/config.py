from langchain_ollama import ChatOllama


def get_model() -> ChatOllama:
    return ChatOllama(
        model="qwen3.5:9b",
        base_url="http://localhost:11434",
        temperature=0.2,
        num_ctx=32768,
        think=False,
    )