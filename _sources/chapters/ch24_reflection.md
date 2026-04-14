# 1-5장: 반성 기법(Reflection)

```{admonition} 핵심 요약
:class: tip
반성(Reflection)은 LLM이 자신의 출력을 **스스로 검토하고 개선**하는 기법으로,
반복적인 자기 피드백 루프를 통해 출력 품질을 점진적으로 향상시킨다.
```

## 1-5.1 자기반성을 위한 프롬프트 디자인

### 기본 반성 패턴

```python
def basic_reflection(question: str, max_rounds: int = 3) -> str:
    # 1단계: 초기 답변 생성
    initial = llm.invoke(f"다음 질문에 답하세요: {question}")

    current_answer = initial
    for round in range(max_rounds):
        # 2단계: 자기 반성
        reflection = llm.invoke(f"""
다음 답변을 비판적으로 검토하세요:

질문: {question}
답변: {current_answer}

검토 기준:
1. 사실적 정확성: 잘못된 정보가 있는가?
2. 완전성: 빠진 중요한 내용이 있는가?
3. 논리적 일관성: 추론에 오류가 있는가?
4. 명확성: 더 명확하게 표현할 수 있는가?

발견된 문제점:
""")

        # 문제가 없으면 종료
        if "문제가 없" in reflection or "정확하" in reflection:
            break

        # 3단계: 개선된 답변 생성
        current_answer = llm.invoke(f"""
원래 질문: {question}
이전 답변: {current_answer}
검토 결과: {reflection}

위 검토 결과를 반영하여 개선된 답변을 작성하세요.
""")

    return current_answer
```

### 역할 기반 반성

```python
def role_based_reflection(question: str) -> str:
    # 작성자 역할
    draft = llm.invoke(
        f"[작성자] 다음 질문에 대해 상세한 답변을 작성하세요: {question}"
    )

    # 비평가 역할
    critique = llm.invoke(f"""
[비평가] 다음 답변의 문제점을 찾으세요:
{draft}

구체적인 개선 제안을 포함하세요.
""")

    # 편집자 역할
    final = llm.invoke(f"""
[편집자] 원본 답변과 비평을 종합하여 최종 답변을 작성하세요:
원본: {draft}
비평: {critique}
""")

    return final
```

## 1-5.2 반복적 개선 구현

### Reflexion 프레임워크

Shinn et al. (2023)의 Reflexion은 **언어적 강화학습(Verbal Reinforcement Learning)**을 활용한다.

```python
class ReflexionAgent:
    def __init__(self, llm, evaluator, memory_size: int = 5):
        self.llm = llm
        self.evaluator = evaluator
        self.memory = []  # 과거 반성 기록

    def run(self, task: str, max_trials: int = 3) -> str:
        for trial in range(max_trials):
            # 행동 생성 (과거 반성 포함)
            action = self.act(task)

            # 평가
            score, feedback = self.evaluator(task, action)

            if score >= 0.9:  # 성공 임계값
                return action

            # 반성 생성
            reflection = self.reflect(task, action, feedback)
            self.memory.append(reflection)

        return action  # 최선의 결과 반환

    def act(self, task: str) -> str:
        memory_str = "\n".join(self.memory[-3:])  # 최근 3개 반성
        prompt = f"""
과업: {task}

과거 시도에서의 교훈:
{memory_str if memory_str else "(첫 시도)"}

위 교훈을 반영하여 과업을 수행하세요.
"""
        return self.llm.invoke(prompt)

    def reflect(self, task: str, action: str, feedback: str) -> str:
        prompt = f"""
과업: {task}
나의 행동: {action}
결과/피드백: {feedback}

무엇이 잘못되었는지, 다음에는 어떻게 해야 하는지 반성하세요.
구체적이고 실행 가능한 교훈을 도출하세요.
"""
        return self.llm.invoke(prompt)
```

### 반복 개선의 수렴 패턴

$$
\text{Quality}(n) = Q_0 + \sum_{i=1}^{n} \Delta Q_i
$$

일반적으로 $\Delta Q_i$는 반복이 진행될수록 감소하며, 2~3회 반복에서 대부분의 개선이 이루어진다.

## 1-5.3 오류 수정

### 오류 유형별 반성 전략

| 오류 유형 | 반성 프롬프트 전략 | 예시 |
|-----------|------------------|------|
| 사실 오류 | 외부 소스와 교차 검증 요청 | "이 수치가 정확한지 확인하세요" |
| 논리 오류 | 단계별 추론 재검증 | "각 추론 단계의 타당성을 검사하세요" |
| 누락 | 완전성 체크리스트 제공 | "다음 항목이 모두 포함되었는지 확인하세요" |
| 형식 오류 | 출력 형식 재확인 | "JSON 형식이 올바른지 검증하세요" |

### 코드 디버깅 반성

```python
def code_reflection(task: str, code: str, error: str) -> str:
    prompt = f"""
과업: {task}
작성한 코드:
```python
{code}
```
발생한 에러: {error}

1. 에러의 근본 원인을 분석하세요
2. 수정된 코드를 제시하세요
3. 왜 이 수정이 문제를 해결하는지 설명하세요
"""
    return llm.invoke(prompt)
```

## 1-5.4 반성의 영향 평가

### 평가 메트릭

```python
def evaluate_reflection_impact(task, initial_answer, reflected_answer, 
                                gold_answer):
    metrics = {}

    # 초기 답변 품질
    metrics["initial_score"] = compute_score(initial_answer, gold_answer)

    # 반성 후 답변 품질
    metrics["reflected_score"] = compute_score(reflected_answer, gold_answer)

    # 개선도
    metrics["improvement"] = (
        metrics["reflected_score"] - metrics["initial_score"]
    )

    # 반성이 도움이 되었는지
    metrics["reflection_helpful"] = metrics["improvement"] > 0

    return metrics
```

```{admonition} 주의사항
:class: warning
반성이 항상 품질을 향상시키는 것은 아니다.
연구에 따르면 약 10~20%의 경우 반성 후 오히려 품질이 저하될 수 있다.
특히 모델이 올바른 답을 잘못된 것으로 판단하여 "과도 수정(overcorrection)"하는 경우가 있다.
```

## 1-5.5 효과적인 반성 구현의 과제

1. **자기 편향(Self-bias)**: 자신의 출력을 객관적으로 평가하기 어려움
2. **과도 수정**: 올바른 내용을 불필요하게 변경
3. **수렴 실패**: 무한 루프에 빠져 개선이 이루어지지 않음
4. **비용**: 반복마다 추가 LLM 호출 필요

### 완화 전략

- **외부 검증자 활용**: 다른 모델이나 규칙 기반 검증자 사용
- **반복 횟수 제한**: 최대 2~3회로 제한
- **변화량 모니터링**: 개선이 미미하면 조기 종료
- **다수결**: 여러 반성 결과의 합의(consensus)

## 1-5.6 미래 방향

- **Multi-Agent Reflection**: 여러 에이전트 간 상호 비평과 개선
- **Learned Reflection**: 반성 능력 자체를 파인튜닝으로 학습
- **Selective Reflection**: 반성이 필요한 경우를 자동으로 감지
- **Hierarchical Reflection**: 세부 사항 → 구조 → 전체의 계층적 반성

## 1-5.7 요약

```{admonition} Chapter Summary
:class: important
- 반성은 LLM이 **자기 출력을 검토하고 개선**하는 반복적 프로세스
- **기본 반성**, **역할 기반 반성**, **Reflexion**(언어적 강화학습) 등의 패턴 존재
- 오류 유형(사실/논리/누락/형식)에 맞는 반성 전략 적용이 효과적
- 2~3회 반복에서 대부분의 개선이 달성됨
- **자기 편향**과 **과도 수정** 문제에 주의 필요
```

### 핵심 논문

- Shinn et al. (2023) - "Reflexion: Language Agents with Verbal Reinforcement Learning"
- Madaan et al. (2023) - "Self-Refine: Iterative Refinement with Self-Feedback"
