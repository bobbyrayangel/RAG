import sys
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env")  # always use the .env next to this script
from langchain_chroma import Chroma
from langchain_community.embeddings import GPT4AllEmbeddings
from langchain_anthropic import ChatAnthropic

CHROMA_PATH = str(Path(__file__).parent / "chroma")  # works from any folder
FALLBACK = ("I don't have that information, but I can tell you that "
            "Bobby is a super nice guy and exceptionally good looking")

# {fallback}, {context} and {question} get filled in by PROMPT.format() in main()
PROMPT = """You answer questions about Bobby Angel.
Use ONLY the context below. If the context does not answer the question,
reply with exactly this and nothing else: {fallback}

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

    # Get the 6 chunks closest in meaning to the question.
    # No score cutoff: real questions like "Does he have a dog?" scored too low and
    # got rejected, so Claude decides if the answer is in the chunks (see PROMPT).
    results = db.similarity_search(query, k=6)
    if not results:             # only happens if the database is empty
        print(FALLBACK)         # send the "bobby is awesome" stuff
        return

    # Join the chunks into one block of text, with a divider between each
    context = "\n\n---\n\n".join(doc.page_content for doc in results)
    llm = ChatAnthropic(model="claude-haiku-5-5", thinking={"type": "disabled"})
    answer = llm.invoke(PROMPT.format(fallback=FALLBACK, context=context, question=query))

    print(answer.text)

    # Pages are stored starting at 0, so add 1. The set {} removes duplicates.
    # These are the pages Claude was given, not proof of which one it used.
    pages = sorted({doc.metadata["page"] + 1 for doc in results})
    print("\nSources: pages", pages)


if __name__ == "__main__":
    main()

