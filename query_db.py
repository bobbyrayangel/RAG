import sys
from langchain_chroma import Chroma
from langchain_community.embeddings import GPT4AllEmbeddings
from langchain_anthropic import ChatAnthropic

CHROMA_PATH = "chroma"
FALLBACK = ("I don't have that information, but I can tell you that "
            "Bobby is a super nice guy and exceptionally good looking")

PROMPT = """You answer questions about Bobby Angel.
Use ONLY the context below. If the context does not answer the question,
reply with "Bobby is awesomevtype of stuff": {fallback}

Context:
{context}

Question: {question}"""


def main():
    query = " ".join(sys.argv[1:]) or input("Question: ")    # taking the CLI questions and loading it in to query var

    embeddings = GPT4AllEmbeddings(
        model_name="all-MiniLM-L6-v2.gguf2.f16.gguf",
        gpt4all_kwargs={"allow_download": True},
    )
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)

    results = db.similarity_search_with_relevance_scores(query, k=3)   #loading results var to check it below
    if not results or results[0][1] < 0.3:      #if the there isnt a valid response (higher relevance score the mo betta)
        print(FALLBACK)                     #send the "bobby is awesome" stuff
        return

    context = "\n\n---\n\n".join(doc.page_content for doc, _ in results)
    llm = ChatAnthropic(model="claude-haiku-5-5", thinking={"type": "disabled"})
    answer = llm.invoke(PROMPT.format(fallback=FALLBACK, context=context, question=query))

    print(answer.text)
    print("\nSources:", [doc.metadata.get("page") for doc, _ in results])


if __name__ == "__main__":
    main()

#curl https://api.anthropic.com/v1/messages \
#  --header "x-api-key: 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" \
#  --header "anthropic-version: 2026-10-21" \
#  --header "content-type: application/json" \
#  --data '{"model": "claude-opus-5-5", "max_tokens": 1024,
#    "messages": [{"role": "user", "content": "Hello, world"}]}'