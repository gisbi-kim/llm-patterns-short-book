# 2-4장: RAG 시스템 평가

```{admonition} 핵심 요약
:class: tip
RAG 시스템 평가는 **검색 품질**과 **생성 품질**을 모두 측정해야 하며,
자동화된 지표와 인간 평가를 결합한 다면적 접근이 필요하다.
```

## 2-4.1 RAG 시스템 평가의 도전 과제

### 2-4.1.1 검색과 생성의 상호작용

검색이 좋아도 생성이 나쁠 수 있고, 그 반대도 가능하다.
**어느 컴포넌트가 최종 품질에 영향을 미치는지** 분리(attribution)하기 어렵다.

### 2-4.1.2 컨텍스트 민감형 평가

같은 질문도 검색된 문서에 따라 답변이 달라지므로, 평가가 검색 결과에 의존적이다.

### 2-4.1.3~2-4.1.8 기타 도전 과제

| 과제 | 설명 |
|------|------|
| 사실적 정확성 넘어서 | 유용성, 완전성, 적시성 등 다차원 평가 필요 |
| 자동 지표의 한계 | BLEU/ROUGE가 의미적 품질을 제대로 반영 못함 |
| 오류 분석 어려움 | 검색 오류 vs 생성 오류 구분 난이 |
| 다양한 시나리오 | 사실형, 추론형, 비교형 등 질문 유형별 평가 필요 |
| 동적 지식 | 시간에 따라 변하는 정보의 최신성 평가 |
| 계산 비용 | 대규모 평가의 시간/비용 부담 |

## 2-4.2 검색 품질 평가 지표

### 2-4.2.1 Recall@k

상위 $k$개의 검색 결과에 관련 문서가 포함된 비율:

$$
\text{Recall@k} = \frac{|\text{relevant docs in top-k}|}{|\text{total relevant docs}|}
$$

```python
def recall_at_k(retrieved_ids: list, relevant_ids: set, k: int) -> float:
    top_k = set(retrieved_ids[:k])
    return len(top_k & relevant_ids) / len(relevant_ids)
```

### 2-4.2.2 Precision@k

상위 $k$개 중 실제로 관련 있는 문서의 비율:

$$
\text{Precision@k} = \frac{|\text{relevant docs in top-k}|}{k}
$$

### 2-4.2.3 평균 역순위(MRR)

첫 번째 관련 문서의 순위에 대한 역수:

$$
\text{MRR} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}
$$

```python
def mrr(queries_results: list[tuple[list, set]]) -> float:
    reciprocal_ranks = []
    for retrieved, relevant in queries_results:
        for rank, doc_id in enumerate(retrieved, 1):
            if doc_id in relevant:
                reciprocal_ranks.append(1.0 / rank)
                break
        else:
            reciprocal_ranks.append(0.0)
    return sum(reciprocal_ranks) / len(reciprocal_ranks)
```

### 2-4.2.4 정규화된 할인 누적 이득(NDCG@k)

순위가 높을수록 가중치를 더 부여:

$$
\text{DCG@k} = \sum_{i=1}^{k} \frac{2^{rel_i} - 1}{\log_2(i+1)}
$$

$$
\text{NDCG@k} = \frac{\text{DCG@k}}{\text{IDCG@k}}
$$

```python
import numpy as np

def ndcg_at_k(relevances: list[int], k: int) -> float:
    """relevances: 각 검색 결과의 관련도 점수 리스트"""
    dcg = sum(
        (2**rel - 1) / np.log2(i + 2)
        for i, rel in enumerate(relevances[:k])
    )
    ideal = sorted(relevances, reverse=True)[:k]
    idcg = sum(
        (2**rel - 1) / np.log2(i + 2)
        for i, rel in enumerate(ideal)
    )
    return dcg / idcg if idcg > 0 else 0.0
```

## 2-4.3 검색 지표에 관한 고려 사항

- **k 값 선택**: LLM 컨텍스트 윈도우와 비용을 고려하여 결정 (보통 k=3~10)
- **관련도 이진 vs 등급**: 이진(0/1)보다 등급(0~3)이 더 세밀한 평가 가능
- **지표 간 트레이드오프**: Recall을 높이면 Precision이 낮아지는 경향

## 2-4.4 검색된 정보의 관련성 평가

### 2-4.4.1 LLM-as-Judge로 관련성 평가

```python
def llm_relevance_judge(question: str, document: str, llm) -> dict:
    prompt = f"""
질문: {question}
문서: {document}

이 문서가 질문에 답하는 데 얼마나 도움이 되는지 평가하세요:
- 점수 (1-5): 1=전혀 관련없음, 5=직접적으로 답변 포함
- 이유: 한 줄로 설명

출력 형식:
점수: [1-5]
이유: [설명]
"""
    return parse_evaluation(llm.invoke(prompt))
```

## 2-4.5 검색이 생성 성능에 미치는 영향 측정

### 2-4.5.1 주요 지표

| 지표 | 설명 | 측정 방법 |
|------|------|----------|
| Faithfulness | 답변이 검색 결과에 기반하는지 | LLM-as-Judge |
| Answer Relevancy | 답변이 질문에 적합한지 | 임베딩 유사도 |
| Context Recall | 관련 정보가 검색되었는지 | gold answer 대비 |
| Context Precision | 검색 결과 중 유용한 비율 | LLM-as-Judge |

### RAGAS 프레임워크

```python
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_recall,
    context_precision
)

# 평가 데이터 준비
eval_data = {
    "question": ["트랜스포머란?"],
    "answer": ["트랜스포머는 어텐션 메커니즘 기반의..."],
    "contexts": [["Vaswani et al. (2017)이 제안한..."]],
    "ground_truth": ["트랜스포머는 2017년에 제안된 시퀀스 모델..."]
}

result = evaluate(
    dataset=eval_data,
    metrics=[faithfulness, answer_relevancy, 
             context_recall, context_precision]
)
print(result)
```

## 2-4.6 RAG 시스템의 종단 간 평가

### 2-4.6.1 평가 전략

```python
class RAGEvaluator:
    def evaluate_end_to_end(self, test_set: list[dict]) -> dict:
        metrics = {
            "retrieval": {"recall": [], "precision": [], "mrr": []},
            "generation": {"faithfulness": [], "relevancy": [], 
                          "correctness": []},
            "end_to_end": {"exact_match": [], "f1": []}
        }

        for sample in test_set:
            question = sample["question"]
            gold_answer = sample["answer"]
            gold_contexts = sample["contexts"]

            # RAG 실행
            retrieved_docs, generated_answer = self.rag_system(question)

            # 검색 평가
            metrics["retrieval"]["recall"].append(
                recall_at_k(retrieved_docs, gold_contexts, k=5)
            )

            # 생성 평가
            metrics["generation"]["faithfulness"].append(
                self.judge_faithfulness(generated_answer, retrieved_docs)
            )

            # 종단간 평가
            metrics["end_to_end"]["f1"].append(
                token_f1(generated_answer, gold_answer)
            )

        return {k: {m: np.mean(v) for m, v in metrics[k].items()} 
                for k in metrics}
```

## 2-4.7 RAG에 대한 인간 평가 기법

### 2-4.7.1 인간 평가 모범 사례

- **이중 평가**: 최소 2명의 평가자가 독립적으로 평가
- **명확한 가이드라인**: 평가 기준과 예시를 상세히 제공
- **블라인드 평가**: 어떤 시스템의 출력인지 숨김

### 평가 항목

```
1. 정확성 (1-5): 답변이 사실적으로 정확한가?
2. 완전성 (1-5): 질문의 모든 측면에 답했는가?
3. 관련성 (1-5): 불필요한 정보 없이 적합한 답변인가?
4. 유용성 (1-5): 실제로 사용자에게 도움이 되는가?
5. 근거 (1-5): 답변의 근거가 명시되어 있는가?
```

## 2-4.8 RAG 평가용 벤치마크와 데이터셋

| 벤치마크 | 과업 유형 | 규모 | 특징 |
|---------|----------|------|------|
| Natural Questions | 오픈도메인 QA | 307K | Wikipedia 기반 |
| HotpotQA | 멀티홉 QA | 113K | 다문서 추론 필요 |
| MS MARCO | 검색+QA | 1M+ | 실제 검색 쿼리 |
| KILT | 다양한 지식 과업 | 여러 | 통합 벤치마크 |
| RGB | RAG 특화 | - | 노이즈, 반사실 포함 |

## 2-4.9 요약

```{admonition} Chapter Summary
:class: important
- RAG 평가는 **검색**(Recall, Precision, MRR, NDCG)과 **생성**(Faithfulness, Relevancy)을 분리 평가
- **RAGAS** 같은 프레임워크로 자동화된 종합 평가 가능
- **LLM-as-Judge**가 인간 평가의 효율적 대안으로 부상
- 인간 평가는 여전히 골드 스탠다드이나 비용이 높음
- 검색-생성 상호작용의 **오류 귀인(attribution)**이 핵심 과제
```

### 핵심 논문/도구

- Es et al. (2023) - "RAGAS: Automated Evaluation of Retrieval Augmented Generation"
- Chen et al. (2024) - "Benchmarking Large Language Models in Retrieval-Augmented Generation"
