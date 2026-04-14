# 1-4장: 무관찰 추리(ReWOO)

```{admonition} 핵심 요약
:class: tip
ReWOO(Reasoning Without Observation)는 ReAct의 개선 버전으로,
**모든 추론과 계획을 먼저 수립**한 뒤 도구를 실행하여 토큰 소비와 지연을 크게 줄이는 기법이다.
```

## 1-4.1 랭그래프로 ReWOO 구현하기

### ReAct vs ReWOO

```
ReAct (교차 실행):
  Thought₁ → Action₁ → Observation₁ → Thought₂ → Action₂ → Observation₂ → ...
  (매 단계 LLM 호출)

ReWOO (계획 선행):
  [Planner] Thought₁, Plan₁, Thought₂, Plan₂, ... (LLM 1회)
  [Worker]  Action₁ → Obs₁, Action₂ → Obs₂, ...   (도구 실행만)
  [Solver]  최종 답변 생성                           (LLM 1회)
```

**핵심 차이**: ReWOO는 Observation을 기다리지 않고 **전체 계획을 한 번에 수립**한다.

### LangGraph 기반 구현

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated
import operator

class ReWOOState(TypedDict):
    task: str
    plan: str           # Planner 출력
    steps: list[dict]   # 파싱된 단계들
    results: dict       # Worker 실행 결과
    answer: str         # Solver 최종 답변

def planner(state: ReWOOState) -> ReWOOState:
    """전체 계획을 한 번에 수립"""
    prompt = f"""
주어진 과업을 해결하기 위한 단계별 계획을 세우세요.
각 단계에서 사용할 도구와 입력을 명시하세요.
이전 단계의 결과는 #E[n]으로 참조할 수 있습니다.

과업: {state['task']}

형식:
Plan: [추론]
#E1 = Tool[입력]
Plan: [추론]  
#E2 = Tool[입력, #E1 참조 가능]
...
"""
    plan = llm.invoke(prompt)
    steps = parse_plan(plan)
    return {"plan": plan, "steps": steps}

def worker(state: ReWOOState) -> ReWOOState:
    """계획된 도구들을 순차 실행"""
    results = {}
    for step in state["steps"]:
        tool_name = step["tool"]
        tool_input = step["input"]

        # 이전 결과 참조 치환: #E1 → 실제 결과
        for ref, result in results.items():
            tool_input = tool_input.replace(ref, result)

        results[step["id"]] = execute_tool(tool_name, tool_input)

    return {"results": results}

def solver(state: ReWOOState) -> ReWOOState:
    """수집된 정보로 최종 답변 생성"""
    prompt = f"""
과업: {state['task']}
계획: {state['plan']}
수집된 정보: {state['results']}

위 정보를 종합하여 과업에 대한 최종 답변을 작성하세요.
"""
    answer = llm.invoke(prompt)
    return {"answer": answer}

# 그래프 구성
graph = StateGraph(ReWOOState)
graph.add_node("planner", planner)
graph.add_node("worker", worker)
graph.add_node("solver", solver)

graph.set_entry_point("planner")
graph.add_edge("planner", "worker")
graph.add_edge("worker", "solver")
graph.add_edge("solver", END)

app = graph.compile()
```

### 변수 참조 시스템 (#E)

```
Plan: 한국의 GDP를 검색한다
#E1 = Search[한국 GDP 2024]
Plan: 한국의 인구를 검색한다
#E2 = Search[한국 인구 2024]
Plan: 1인당 GDP를 계산한다
#E3 = Calculate[#E1 / #E2]
```

`#E3`의 입력에서 `#E1`과 `#E2`는 Worker 실행 시 실제 결과로 치환된다.

## 1-4.2 ReWOO의 장점

### 토큰 효율성

| 방식 | LLM 호출 수 | 토큰 소비 (상대적) |
|------|------------|-------------------|
| ReAct (5단계) | 5회 | 100% (기준) |
| ReWOO (5단계) | 2회 (Plan + Solve) | ~37% |

$$
\text{ReWOO 토큰} \approx \frac{T_{\text{plan}} + T_{\text{solve}}}{T_{\text{plan}} + \sum_{i=1}^{n}(T_{\text{thought}_i} + T_{\text{obs}_i})} \times T_{\text{ReAct}}
$$

### 지연 시간 감소

- 도구 실행이 LLM 추론과 분리되므로 **도구 호출을 병렬화** 가능
- 독립적인 도구 호출(#E1, #E2)은 동시에 실행 가능

```python
import asyncio

async def parallel_worker(state: ReWOOState) -> ReWOOState:
    """독립적인 도구 호출을 병렬 실행"""
    # 의존성 그래프 분석
    dep_graph = analyze_dependencies(state["steps"])

    results = {}
    for batch in dep_graph.topological_batches():
        # 같은 배치 내의 도구들은 병렬 실행
        tasks = [
            execute_tool_async(step["tool"], 
                             resolve_refs(step["input"], results))
            for step in batch
        ]
        batch_results = await asyncio.gather(*tasks)
        for step, result in zip(batch, batch_results):
            results[step["id"]] = result

    return {"results": results}
```

### 기타 장점

1. **단순한 구조**: Plan → Work → Solve의 3단계로 명확
2. **디버깅 용이**: 계획과 실행이 분리되어 어느 단계에서 문제가 있는지 쉽게 파악
3. **비용 예측 가능**: LLM 호출 횟수가 고정적 (2회)

## 1-4.3 품질 평가와 윤리적 고려 사항

### 품질 평가

```python
def evaluate_rewoo(task, plan, results, answer, gold_answer):
    metrics = {}

    # 계획 품질
    metrics["plan_completeness"] = all_required_info_planned(plan, task)
    metrics["plan_efficiency"] = count_unnecessary_steps(plan) == 0

    # 실행 품질
    metrics["execution_success_rate"] = (
        sum(1 for r in results.values() if r is not None) / len(results)
    )

    # 답변 정확도
    metrics["answer_accuracy"] = (answer == gold_answer)

    return metrics
```

### ReWOO의 한계

1. **동적 계획 불가**: 중간 결과에 따라 계획을 수정할 수 없음
2. **오류 전파**: 초기 계획이 잘못되면 전체 결과에 영향
3. **복잡한 의존성**: 많은 단계 간 참조가 있으면 계획 수립이 어려움

```{admonition} ReAct vs ReWOO 선택 기준
:class: note
- **ReAct 선택**: 동적으로 계획을 변경해야 하는 복잡한 과업, 오류 복구가 중요한 경우
- **ReWOO 선택**: 비용/지연 최적화가 중요하고, 과업이 비교적 예측 가능한 경우
```

## 1-4.4 미래 방향

- **Adaptive ReWOO**: 계획 실패 시 자동으로 재계획하는 하이브리드 방식
- **Hierarchical Planning**: 상위 계획 → 하위 세부 계획의 계층적 접근
- **Learning to Plan**: 과거 성공/실패 경험에서 계획 패턴 학습
- **ReWOO + Self-Consistency**: 여러 계획을 생성하고 최적의 것 선택

## 1-4.5 요약

```{admonition} Chapter Summary
:class: important
- ReWOO는 **계획(Plan)→실행(Work)→해결(Solve)** 3단계로 구성
- ReAct 대비 **LLM 호출을 2회로 줄여** 토큰과 비용을 ~60% 절감
- **도구 호출 병렬화**가 가능하여 지연 시간도 크게 감소
- 단, 동적 계획 변경이 불가하여 예측 가능한 과업에 더 적합
- LangGraph로 상태 머신 기반 구현이 자연스러움
```

### 핵심 논문

- Xu et al. (2023) - "ReWOO: Decoupling Reasoning from Observations for Efficient Augmented Language Models"
