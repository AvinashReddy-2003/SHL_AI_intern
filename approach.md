# Approach Document: Conversational SHL Assessment Recommender

## Design Choices
The agent is designed as a stateless FastAPI service, maintaining low latency and high availability. It integrates a local vector store (FAISS) for precise matching of unstructured queries against the structured and textual data in the SHL catalog. 
The LLM component is powered by Gemini 2.5 Flash via `google-genai` for fast, cost-effective inference. The process operates in two steps per `/chat` request:
1. **Query Extraction**: Analyze the conversation history to extract clear constraints or detect out-of-scope interactions.
2. **Context-Augmented Generation**: If a query is identified, search the vector store and inject the top results into the prompt context to generate grounded recommendations formatted as structured JSON.

## Retrieval Setup
- **Vector Store**: FAISS (`IndexFlatIP`)
- **Embedding Model**: `all-MiniLM-L6-v2` via `SentenceTransformers`
- **Indexing Strategy**: Each assessment's `name`, `description`, `job_levels`, and `keys` are concatenated into a single string. This approach ensures that both semantic similarity (via the description) and exact keyword overlap (via keys/job levels) are captured in the embedding space. Normalizing vectors with L2 norm converts the inner product search into cosine similarity, which is optimal for text embeddings.

## Prompt Design
The prompt is divided into two distinct calls to prevent "context pollution":
1. **Extraction Prompt**: A strict instruction focusing purely on translating multi-turn dialogue into a singular set of constraints or outputting "NO_SEARCH" for off-topic/vague queries.
2. **Response Generation Prompt**: Uses Gemini's `system_instruction` parameter to set firm rules (CLARIFY, RECOMMEND, REFINE, COMPARE, STAY IN SCOPE). The catalog subset is injected clearly alongside the conversation history. We enforce schema compliance using `response_schema`, ensuring the model guarantees the exact JSON structure without need for complex regex parsing.

## Evaluation Approach
- **Behavior Probes**: Ensured strict adherence to rules like refusing off-topic requests and only returning empty lists during clarification phases.
- **Recall@K**: Evaluated the precision of the FAISS retriever against sample conversations to ensure the right tests (e.g., OPQ, GSA) appear in the top 10 list before generating final LLM output.
- **What Didn't Work**: Initially, providing the entire catalog to the LLM directly was attempted but proved too large for context limits and led to hallucinations or skipped items. Similarly, directly querying the LLM without vector retrieval resulted in recommendations of generic non-SHL tests. Introducing FAISS solved the hallucination and scoping issues entirely.
- **AI Tools Used**: Agentic coding (Google Gemini/Antigravity) was used to accelerate boilerplate creation for FastAPI, FAISS indexing logic, and prompt structuring. All architectural decisions, prompt tuning, and logic reviews were manually supervised.
