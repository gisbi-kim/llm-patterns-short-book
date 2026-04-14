# 1-1장: 사고 연쇄(Chain-of-Thought) 프롬프팅

```{admonition} 핵심 요약
:class: tip
Chain-of-Thought(CoT) 프롬프팅은 LLM에게 **중간 추론 단계를 명시적으로 생성**하도록 유도하여,
복잡한 문제 해결 능력을 비약적으로 향상시키는 기법이다.
```

## 1-1.1 효과적인 CoT 프롬프트 디자인

### CoT란 무엇인가?

CoT 프롬프팅은 Wei et al. (2022)이 제안한 기법으로, LLM이 최종 답변에 도달하기 전에
**단계별 추론 과정(reasoning steps)**을 생성하도록 유도한다.

$$
P(\text{answer} | \text{question}) \rightarrow P(\text{step}_1, \text{step}_2, \ldots, \text{step}_n, \text{answer} | \text{question})
$$

### Zero-shot CoT vs Few-shot CoT

**Zero-shot CoT**: 단순히 "단계별로 생각해보자(Let's think step by step)"를 추가

```python
prompt = """
Q: 한 가게에서 사과 5개를 샀고, 각 사과는 800원입니다.
   그리고 배 3개를 샀는데, 각 배는 1200원입니다.
   총 얼마를 지불했나요?

A: 단계별로 생각해봅시다.
"""
```

**Few-shot CoT**: 추론 과정이 포함된 예시를 함께 제공

```python
prompt = """
Q: 연필 3자루를 500원에 샀고, 지우개 2개를 300원에 샀습니다. 총 비용은?
A: 연필 비용 = 3 × 500 = 1500원
   지우개 비용 = 2 × 300 = 600원
   총 비용 = 1500 + 600 = 2100원
   답: 2100원

Q: 한 가게에서 사과 5개를 샀고, 각 사과는 800원입니다.
   그리고 배 3개를 샀는데, 각 배는 1200원입니다.
   총 얼마를 지불했나요?
A:
"""
```

### 효과적인 CoT 프롬프트의 원칙

1. **분해 가능성(Decomposability)**: 문제를 논리적 하위 단계로 나눌 수 있어야 함
2. **명시성(Explicitness)**: 각 단계의 추론 근거를 명확히 서술
3. **일관성(Consistency)**: 예시 간 추론 스타일의 통일
4. **점진성(Gradualism)**: 작은 단계에서 큰 단계로 점진적 확장

```{admonition} 연구자 팁
:class: note
CoT는 **모델 크기가 클수록** 효과가 두드러진다.
일반적으로 100B+ 파라미터 모델에서 가장 큰 성능 향상을 보인다 (emergent ability).
소형 모델에서는 오히려 성능이 떨어질 수 있다.
```

## 1-1.2 문제 해결을 위한 CoT 프롬프팅 사용

### 적용 가능한 문제 유형

| 문제 유형 | CoT 효과 | 예시 |
|-----------|---------|------|
| 산술 추론 | 매우 높음 | GSM8K, MATH |
| 상식 추론 | 높음 | CommonsenseQA |
| 기호 추론 | 높음 | Last Letter Concatenation |
| 논리 추론 | 중간~높음 | 연역/귀납 문제 |
| 코드 생성 | 중간 | 알고리즘 문제 분해 |

### 실전 예시: 다단계 수학 문제

```python
from openai import OpenAI

client = OpenAI()

def solve_with_cot(question: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4",
        messages=[
            {"role": "system", "content": "복잡한 문제를 단계별로 풀어주세요. "
                                          "각 단계에서 중간 결과를 명시하세요."},
            {"role": "user", "content": question}
        ],
        temperature=0
    )
    return response.choices[0].message.content

# 예시
question = """
어떤 공장에서 하루에 제품 A를 120개, 제품 B를 80개 생산합니다.
제품 A의 불량률은 5%, 제품 B의 불량률은 3%입니다.
하루에 생산되는 전체 불량품 수와 전체 불량률을 구하세요.
"""
print(solve_with_cot(question))
```

## 1-1.3 CoT 프롬프팅을 다른 기법과 결합하기

### Self-Consistency (자기 일관성)

Wang et al. (2022)이 제안한 방법으로, **여러 번의 CoT 추론 경로를 샘플링**한 뒤
**다수결(majority voting)**로 최종 답을 선택한다.

$$
\hat{a} = \arg\max_{a} \sum_{i=1}^{N} \mathbb{1}[\text{CoT}_i \rightarrow a]
$$

```python
import collections

def self_consistency_cot(question: str, n_samples: int = 5) -> str:
    answers = []
    for _ in range(n_samples):
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": "단계별로 풀어주세요."},
                {"role": "user", "content": question}
            ],
            temperature=0.7  # 다양한 추론 경로 생성
        )
        # 최종 답변 추출 (실제로는 파싱 로직 필요)
        answer = extract_final_answer(response.choices[0].message.content)
        answers.append(answer)

    # 다수결
    counter = collections.Counter(answers)
    return counter.most_common(1)[0][0]
```

### CoT + Few-shot + Role Prompting

```python
prompt = """
당신은 수학 교수입니다. 문제를 풀 때 다음 원칙을 따르세요:
1. 주어진 조건을 먼저 정리하세요
2. 필요한 공식이나 개념을 명시하세요
3. 단계별로 계산하세요
4. 최종 답을 검증하세요

[예시]
Q: 반지름 5cm인 원의 넓이는?
A:
- 주어진 조건: r = 5cm
- 사용할 공식: A = πr²
- 계산: A = π × 5² = π × 25 = 25π ≈ 78.54 cm²
- 검증: √(A/π) = √25 = 5 ✓
- 답: 약 78.54 cm²

Q: {user_question}
A:
"""
```

## 1-1.4 CoT 프롬프팅 출력을 평가하기

### 평가 차원

1. **정확성(Correctness)**: 최종 답이 올바른가?
2. **추론 충실성(Faithfulness)**: 추론 과정이 논리적으로 타당한가?
3. **완전성(Completeness)**: 필요한 모든 단계가 포함되어 있는가?
4. **효율성(Efficiency)**: 불필요한 단계 없이 간결한가?

### 평가 지표

```python
def evaluate_cot(question, predicted_steps, predicted_answer, 
                 gold_steps, gold_answer):
    """CoT 출력 평가"""
    metrics = {}

    # 1. 최종 답 정확도
    metrics["answer_accuracy"] = (predicted_answer == gold_answer)

    # 2. 단계별 정확도
    correct_steps = sum(1 for p, g in zip(predicted_steps, gold_steps)
                        if p == g)
    metrics["step_accuracy"] = correct_steps / len(gold_steps)

    # 3. 추론 일관성 (각 단계가 이전 단계로부터 논리적으로 도출되는지)
    metrics["coherence"] = check_logical_coherence(predicted_steps)

    return metrics
```

```{admonition} 중요 관찰
:class: warning
CoT에서 **추론 과정이 올바른데 답이 틀리는 경우**와
**추론 과정이 틀린데 답이 맞는 경우** 모두 존재한다.
따라서 최종 답만으로 평가하면 CoT의 실제 효과를 과대/과소 평가할 수 있다.
```

## 1-1.5 CoT 프롬프팅의 한계

### 주요 한계점

1. **소형 모델에서의 비효과성**: ~10B 이하 모델에서는 CoT가 오히려 성능을 저하시킬 수 있음
2. **추론의 불충실성(Unfaithfulness)**: 모델이 생성한 추론 과정이 실제 내부 연산과 일치하지 않을 수 있음
3. **길이 편향(Length Bias)**: 더 긴 추론이 반드시 더 정확하지 않음
4. **도메인 한계**: 창의적 과제나 주관적 판단에는 효과가 제한적
5. **비용과 지연**: 추론 단계 생성으로 인한 토큰 소비 증가와 응답 시간 증가

### 해결 방향

| 한계 | 해결 접근법 |
|------|-----------|
| 소형 모델 비효과 | Knowledge Distillation으로 CoT 능력 전이 |
| 추론 불충실성 | Process Supervision, Verification |
| 길이 편향 | 간결성 제약 추가, Step-level 평가 |
| 비용 증가 | Skeleton-of-Thought (병렬 생성) |

## 1-1.6 미래 방향

- **Process Reward Models (PRM)**: 각 추론 단계에 대한 보상 모델 학습
- **Faithful CoT**: 내부 연산과 일치하는 추론 과정 생성
- **Multimodal CoT**: 이미지, 표, 그래프를 포함한 다중 모달 추론
- **Automatic CoT**: 예시 없이도 최적의 CoT를 자동 생성하는 기법
- **Compressed CoT**: 추론의 질은 유지하면서 토큰 효율을 높이는 방법

## 1-1.7 요약

```{admonition} Chapter Summary
:class: important
- CoT 프롬프팅은 LLM에게 **중간 추론 단계**를 생성하게 하여 복잡한 문제 해결 능력을 향상
- **Zero-shot CoT** ("단계별로 생각하자")와 **Few-shot CoT** (추론 예시 제공) 두 가지 방식 존재
- **Self-Consistency**와 결합하면 다수결로 더 안정적인 결과 도출 가능
- 대형 모델(100B+)에서 가장 효과적이며, 소형 모델에서는 효과가 제한적
- 평가 시 최종 답뿐 아니라 **추론 과정의 충실성**도 함께 확인해야 함
```

### 핵심 논문

- Wei et al. (2022) - "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models"
- Wang et al. (2022) - "Self-Consistency Improves Chain of Thought Reasoning in Language Models"
- Kojima et al. (2022) - "Large Language Models are Zero-Shot Reasoners"
