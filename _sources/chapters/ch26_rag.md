# 2-1장: 검색 증강 생성(RAG)

```{admonition} 핵심 요약
:class: tip
RAG(Retrieval-Augmented Generation)는 LLM의 지식을 **외부 문서 검색으로 보강**하여,
최신 정보 반영과 환각(hallucination) 감소를 달성하는 핵심 아키텍처 패턴이다.
```

## 2-1.1 간단한 RAG 시스템 구축

### RAG의 기본 구조

```
[사용자 질문]
    ↓
[1. Embedding] → 질문을 벡터로 변환
    ↓
[2. Retrieval] → 벡터 DB에서 유사 문서 검색
    ↓
[3. Augmentation] → 검색된 문서를 프롬프트에 포함
    ↓
[4. Generation] → LLM이 문서 기반으로 답변 생성
```

### 기본 구현 (LangChain)

```python
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

# 1. 문서 로드 및 분할
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", ". ", " "]
)
chunks = text_splitter.split_documents(documents)

# 2. 임베딩 및 벡터 저장소 생성
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = FAISS.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 3. RAG 프롬프트
prompt = ChatPromptTemplate.from_template("""
다음 컨텍스트를 바탕으로 질문에 답하세요.
컨텍스트에 없는 내용은 "정보가 없습니다"라고 답하세요.

컨텍스트:
{context}

질문: {question}
답변:
""")

# 4. RAG 체인 구성
llm = ChatOpenAI(model="gpt-4", temperature=0)

rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
)

# 실행
answer = rag_chain.invoke("트랜스포머의 어텐션 메커니즘은 어떻게 작동하나요?")
```

## 2-1.2 검색을 위한 임베딩과 색인 기법

### 2-1.2.1 임베딩(Embedding)

텍스트를 고차원 벡터 공간에 매핑하여 의미적 유사도를 계산할 수 있게 한다.

$$
\text{similarity}(q, d) = \cos(\mathbf{e}_q, \mathbf{e}_d) = \frac{\mathbf{e}_q \cdot \mathbf{e}_d}{\|\mathbf{e}_q\| \|\mathbf{e}_d\|}
$$

### 주요 임베딩 모델 비교

| 모델 | 차원 | MTEB 점수 | 특징 |
|------|------|----------|------|
| text-embedding-3-small | 1536 | ~62 | OpenAI, 저비용 |
| text-embedding-3-large | 3072 | ~64 | OpenAI, 고성능 |
| bge-large-en-v1.5 | 1024 | ~64 | 오픈소스 |
| e5-mistral-7b-instruct | 4096 | ~66 | 오픈소스, 대형 |
| Cohere embed-v3 | 1024 | ~65 | 다국어 강점 |

### 2-1.2.2 색인(Indexing)

#### Flat Index (brute-force)
```python
# 정확하지만 느림 - 소규모 데이터에 적합
index = faiss.IndexFlatL2(dimension)
```

#### IVF (Inverted File Index)
```python
# 근사 검색 - 대규모 데이터에 적합
quantizer = faiss.IndexFlatL2(dimension)
index = faiss.IndexIVFFlat(quantizer, dimension, nlist=100)
index.train(vectors)
index.nprobe = 10  # 검색할 클러스터 수
```

#### HNSW (Hierarchical Navigable Small World)
```python
# 높은 재현율 + 빠른 검색
index = faiss.IndexHNSWFlat(dimension, M=32)
index.hnsw.efConstruction = 200
index.hnsw.efSearch = 64
```

### 색인 방법 비교

| 방법 | 검색 속도 | 메모리 | 재현율 | 적합 규모 |
|------|----------|--------|--------|----------|
| Flat | O(N) | 높음 | 100% | < 100K |
| IVF | O(√N) | 중간 | 95%+ | 100K~10M |
| HNSW | O(log N) | 높음 | 98%+ | 1M~100M |
| PQ | O(√N) | 낮음 | 85%+ | > 10M |

### 2-1.2.3 임베딩, 색인, 검색 시연

```python
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# 임베딩 모델 로드
model = SentenceTransformer('BAAI/bge-large-en-v1.5')

# 문서 임베딩
documents = ["트랜스포머는 어텐션 메커니즘을 사용합니다.",
             "BERT는 양방향 인코더입니다.",
             "GPT는 자기회귀 디코더 모델입니다."]
doc_embeddings = model.encode(documents)

# FAISS 인덱스 생성
dimension = doc_embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)  # 내적(Inner Product) 기반
faiss.normalize_L2(doc_embeddings)    # 코사인 유사도를 위해 정규화
index.add(doc_embeddings)

# 검색
query = "어텐션은 어떻게 작동하나요?"
query_embedding = model.encode([query])
faiss.normalize_L2(query_embedding)

distances, indices = index.search(query_embedding, k=2)
for i, idx in enumerate(indices[0]):
    print(f"Rank {i+1}: {documents[idx]} (score: {distances[0][i]:.4f})")
```

## 2-1.3 검색 질의 작성 전략

### Query Transformation 기법

1. **Query Rewriting**: 원래 질문을 검색에 최적화된 형태로 재작성
2. **HyDE (Hypothetical Document Embeddings)**: 가상의 답변을 먼저 생성하여 검색
3. **Multi-Query**: 여러 관점에서 질의를 생성하여 재현율 향상
4. **Step-back Prompting**: 구체적 질문에서 더 일반적인 질의로 변환

```python
# HyDE 구현
def hyde_retrieval(question: str, retriever, llm) -> list:
    # 1. 가상 답변 생성
    hypothetical_answer = llm.invoke(
        f"다음 질문에 대한 답변을 작성하세요 (정확하지 않아도 됩니다): {question}"
    )

    # 2. 가상 답변으로 검색 (실제 답변과 유사한 문서를 찾을 확률 높음)
    results = retriever.get_relevant_documents(hypothetical_answer)
    return results

# Multi-Query 구현
def multi_query_retrieval(question: str, retriever, llm) -> list:
    # 여러 관점의 질의 생성
    queries = llm.invoke(f"""
다음 질문을 3가지 다른 관점에서 재작성하세요:
원래 질문: {question}
""")

    # 모든 질의로 검색 후 합집합
    all_docs = set()
    for query in parse_queries(queries):
        docs = retriever.get_relevant_documents(query)
        all_docs.update(docs)
    return list(all_docs)
```

## 2-1.4 검색된 정보를 LLM 생성과 통합하기

### 컨텍스트 압축(Context Compression)

검색된 문서에서 질문과 관련된 부분만 추출:

```python
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor

compressor = LLMChainExtractor.from_llm(llm)
compressed_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=retriever
)
```

### 출처 표시(Citation)

```python
citation_prompt = """
다음 컨텍스트를 바탕으로 질문에 답하세요.
각 주장에 대해 [출처N] 형식으로 근거를 표시하세요.

컨텍스트:
[출처1] {doc1}
[출처2] {doc2}
[출처3] {doc3}

질문: {question}
"""
```

## 2-1.5 RAG의 도전 과제와 발전 방향

### 주요 도전 과제

| 과제 | 설명 | 해결 방향 |
|------|------|----------|
| 검색 품질 | 관련 없는 문서 검색 | 리랭킹, 필터링 |
| 청킹 전략 | 최적 분할 크기 결정 | Semantic chunking |
| Lost in the Middle | 중간 문서를 잘 활용 못함 | 컨텍스트 재정렬 |
| 환각 | 검색 결과를 왜곡 | Faithful generation |
| 최신성 | 인덱스 업데이트 지연 | Streaming indexing |

## 2-1.6 요약

```{admonition} Chapter Summary
:class: important
- RAG는 **Retrieve → Augment → Generate** 파이프라인으로 구성
- **임베딩 모델** 선택과 **색인 방법**(Flat, IVF, HNSW)이 검색 성능 결정
- **HyDE**, **Multi-Query** 등의 질의 변환 기법으로 검색 품질 향상
- 컨텍스트 압축과 출처 표시로 생성 품질 개선
- 청킹, 리랭킹, 최신성 유지가 실전에서의 핵심 과제
```

### 핵심 논문

- Lewis et al. (2020) - "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"
- Gao et al. (2023) - "Retrieval-Augmented Generation for Large Language Models: A Survey"
