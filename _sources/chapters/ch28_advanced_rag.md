# 2-3장: 고급 RAG

```{admonition} 핵심 요약
:class: tip
고급 RAG는 기본 RAG의 한계를 극복하기 위해 **다단계 검색, 적응형 검색, 메타학습** 등
정교한 기법을 적용하여 검색과 생성 품질을 크게 향상시킨다.
```

## 2-3.1 다단계 및 반복 검색 기법

### Iterative Retrieval

한 번의 검색으로 부족할 때, **여러 라운드의 검색을 반복**:

```python
def iterative_rag(question: str, retriever, llm, max_rounds: int = 3):
    context = ""
    current_query = question

    for round in range(max_rounds):
        # 검색
        docs = retriever.get_relevant_documents(current_query)
        context += "\n".join([d.page_content for d in docs])

        # 중간 답변 생성 및 평가
        intermediate = llm.invoke(f"""
컨텍스트: {context}
질문: {question}

답변할 수 있으면 답변하고, 추가 정보가 필요하면 
[NEED_MORE: 추가 검색 쿼리]로 응답하세요.
""")

        if "NEED_MORE" not in intermediate:
            return intermediate

        # 다음 라운드 쿼리 추출
        current_query = extract_follow_up_query(intermediate)

    return llm.invoke(f"컨텍스트: {context}\n질문: {question}\n최선의 답변:")
```

### Recursive Retrieval

문서 계층 구조를 활용한 재귀적 검색:

```
Level 1: 문서 요약 검색 → 관련 문서 식별
Level 2: 관련 문서의 섹션 검색 → 관련 섹션 식별
Level 3: 관련 섹션의 구체적 단락 검색 → 최종 컨텍스트
```

```python
class RecursiveRetriever:
    def __init__(self, summary_index, section_index, paragraph_index):
        self.levels = [summary_index, section_index, paragraph_index]

    def retrieve(self, query: str, k_per_level: list[int] = [5, 3, 3]):
        current_docs = None
        for level, k in zip(self.levels, k_per_level):
            if current_docs is None:
                results = level.similarity_search(query, k=k)
            else:
                # 이전 레벨 결과로 범위 제한
                doc_ids = [d.metadata["parent_id"] for d in current_docs]
                results = level.similarity_search(
                    query, k=k, filter={"parent_id": {"$in": doc_ids}}
                )
            current_docs = results
        return current_docs
```

## 2-3.2 컨텍스트와 과업에 기반한 적응형 검색

### Self-RAG (자기 반성적 RAG)

모델이 스스로 **검색 필요성을 판단**하고 **검색 결과의 관련성을 평가**:

```python
class SelfRAG:
    def __init__(self, llm, retriever):
        self.llm = llm
        self.retriever = retriever

    def generate(self, question: str) -> str:
        # 1단계: 검색 필요 여부 판단
        need_retrieval = self.assess_retrieval_need(question)

        if not need_retrieval:
            return self.llm.invoke(question)

        # 2단계: 검색 수행
        docs = self.retriever.get_relevant_documents(question)

        # 3단계: 검색 결과 관련성 평가
        relevant_docs = []
        for doc in docs:
            relevance = self.assess_relevance(question, doc)
            if relevance == "relevant":
                relevant_docs.append(doc)

        # 4단계: 지원(supported) 여부를 판단하며 생성
        response = self.generate_with_support_check(
            question, relevant_docs
        )
        return response

    def assess_retrieval_need(self, question: str) -> bool:
        prompt = f"""
다음 질문에 답하기 위해 외부 검색이 필요한가요?
질문: {question}
[Retrieve] 또는 [No Retrieve]로 답하세요.
"""
        result = self.llm.invoke(prompt)
        return "[Retrieve]" in result

    def assess_relevance(self, question: str, doc) -> str:
        prompt = f"""
질문: {question}
문서: {doc.page_content}
이 문서가 질문에 관련이 있나요? [Relevant] 또는 [Irrelevant]
"""
        result = self.llm.invoke(prompt)
        return "relevant" if "[Relevant]" in result else "irrelevant"
```

### CRAG (Corrective RAG)

검색 결과가 부적절할 때 **자동으로 교정**:

```
[검색 결과 평가]
  ├── Correct → 그대로 사용
  ├── Ambiguous → 지식 정제(Knowledge Refinement) 후 사용
  └── Incorrect → 웹 검색으로 대체
```

## 2-3.3 메타학습을 통한 검색 개선

### 검색 전략 자동 선택

```python
class MetaRetriever:
    """과업 특성에 따라 최적의 검색 전략을 자동 선택"""

    strategies = {
        "factual": dense_retrieval,
        "comparative": multi_query_retrieval,
        "temporal": time_filtered_retrieval,
        "multi_hop": iterative_retrieval,
    }

    def retrieve(self, question: str) -> list:
        # 질문 유형 분류
        question_type = self.classify_question(question)
        # 최적 전략 선택
        strategy = self.strategies[question_type]
        return strategy(question)
```

## 2-3.4 RAG와 다른 프롬프팅 기법의 결합

### RAG + CoT

```python
rag_cot_prompt = """
컨텍스트:
{retrieved_context}

질문: {question}

단계별로 추론하여 답하세요:
1. 먼저 컨텍스트에서 관련 정보를 식별하세요
2. 그 정보를 바탕으로 논리적으로 추론하세요
3. 최종 답변을 도출하세요
"""
```

### RAG + ReAct

```python
# ReAct 에이전트에 RAG 도구 추가
rag_tool = Tool(
    name="KnowledgeBase",
    func=rag_chain.invoke,
    description="내부 문서에서 정보를 검색하여 답변합니다"
)

web_tool = Tool(
    name="WebSearch",
    func=web_search,
    description="웹에서 최신 정보를 검색합니다"
)

# 에이전트가 상황에 따라 RAG 또는 웹 검색 선택
agent = initialize_agent([rag_tool, web_tool], llm)
```

## 2-3.5 RAG의 모호성과 불확실성 처리

### 충돌하는 정보 처리

```python
conflict_prompt = """
검색된 문서들:
{documents}

위 문서들 사이에 서로 상충하는 정보가 있을 수 있습니다.
1. 일치하는 정보와 상충하는 정보를 분리하세요
2. 상충하는 경우, 더 신뢰할 수 있는 출처를 근거와 함께 선택하세요
3. 불확실한 부분은 명시적으로 표시하세요

질문: {question}
"""
```

### 신뢰도 점수 부여

```python
def score_response_confidence(question, context, answer, llm):
    prompt = f"""
질문: {question}
컨텍스트: {context}
생성된 답변: {answer}

답변의 신뢰도를 평가하세요:
- HIGH: 컨텍스트에서 직접적으로 지원됨
- MEDIUM: 컨텍스트에서 부분적으로 지원됨
- LOW: 컨텍스트 지원이 약하거나 추론에 의존
"""
    return llm.invoke(prompt)
```

## 2-3.6 RAG의 대규모 지식 기반 확장

### Scaling 전략

| 전략 | 설명 | 적용 규모 |
|------|------|----------|
| 샤딩(Sharding) | 인덱스를 여러 서버에 분산 | 10M+ 문서 |
| 계층적 인덱싱 | 요약→섹션→단락 단계적 검색 | 100K+ 문서 |
| 라우팅 | 질의 유형에 따라 다른 인덱스 검색 | 다중 도메인 |
| 캐싱 | 빈번한 질의 결과 캐싱 | 높은 QPS |

## 2-3.7 RAG 연구의 미래 방향

- **Long-context RAG**: 100K+ 토큰 윈도우에서의 RAG 최적화
- **Multimodal RAG**: 이미지, 표, 차트를 포함한 검색 및 생성
- **Agentic RAG**: RAG가 에이전트의 도구 중 하나로 통합
- **Personalized RAG**: 사용자별 맞춤형 검색 및 생성
- **Evaluation-driven RAG**: 자동 평가 기반 RAG 파이프라인 최적화

## 2-3.8 요약

```{admonition} Chapter Summary
:class: important
- **반복/재귀 검색**으로 단일 검색의 한계 극복
- **Self-RAG**: 검색 필요성과 결과 관련성을 모델이 스스로 판단
- **CRAG**: 잘못된 검색 결과를 자동 교정
- RAG + CoT, RAG + ReAct 등 **다른 기법과의 결합**으로 시너지
- 충돌하는 정보와 불확실성에 대한 **명시적 처리**가 실전에서 중요
```

### 핵심 논문

- Asai et al. (2023) - "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection"
- Yan et al. (2024) - "Corrective Retrieval Augmented Generation"
- Jiang et al. (2023) - "Active Retrieval Augmented Generation"
