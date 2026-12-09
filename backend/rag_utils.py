
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 2,vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks, model) -> str:

    rules = """
    1. Use only information that is explicitly stated in the retrieved policy information.
    2. Do not use outside knowledge, assumptions, or general hotel practice.
    3. If a retrieved table lists several properties or rate plans, answer only for the property or rate plan named in the query and ignore the other rows.
    4. Include every condition that affects the answer, such as fees, caps, deadlines, taxes, availability, approvals, and exceptions. Quote amounts, times, and limits exactly as written.
    5. If the query has several parts or involves more than one property, answer every part.
    6. State the direct answer in the first sentence, then add the conditions that apply.
    7. Keep the answer short, clear, and in plain language. Do not repeat the question or add unrelated information.
    8. If the policy says to confirm the live property profile, check the reservation, or escalate to a manager, include that instruction.
    9. Do not invent fees, times, deadlines, benefits, or property details.
    10. If the retrieved information does not contain the answer, say: "The available policy documents do not contain enough information to answer this question." and state what is missing. If only part of the query is covered, answer that part and state what is missing.
    11. If the retrieved information conflicts, state the conflict instead of choosing one version.
    """  # Rules that control how the LLM uses the retrieved information and writes the answer

    prompt = f"""
    You are an AI assistant answering questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    {rules}

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
