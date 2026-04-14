# 2-5장: 에이전틱 패턴

```{admonition} 핵심 요약
:class: tip
에이전틱 AI 패턴은 LLM을 **자율적 에이전트**로 활용하여,
목표 설정, 계획, 도구 사용, 메모리 관리, 학습을 통해 복잡한 과업을 해결하는 시스템 아키텍처이다.
```

## 2-5.1 LLM 기반 에이전틱 AI 시스템 소개

### 에이전트의 핵심 구성 요소

```
┌─────────────────────────────────────┐
│            LLM Agent                │
│                                     │
│  ┌──────────┐  ┌──────────────┐    │
│  │ Planning  │  │   Memory     │    │
│  │ (계획)    │  │  (기억)      │    │
│  └──────────┘  └──────────────┘    │
│                                     │
│  ┌──────────┐  ┌──────────────┐    │
│  │ Reasoning │  │ Tool Use     │    │
│  │ (추론)    │  │ (도구 사용)  │    │
│  └──────────┘  └──────────────┘    │
│                                     │
│  ┌──────────────────────────────┐  │
│  │     Action / Execution       │  │
│  │     (행동 / 실행)            │  │
│  └──────────────────────────────┘  │
└─────────────────────────────────────┘
         ↕ 환경(Environment)과 상호작용
```

### 에이전트 vs 단순 LLM 호출

| 특성 | LLM 호출 | 에이전트 |
|------|---------|---------|
| 상호작용 | 단발성 | 반복적/지속적 |
| 도구 사용 | 없음 | 다양한 외부 도구 |
| 메모리 | 없음 (stateless) | 단기/장기 메모리 |
| 계획 | 없음 | 목표 분해 및 계획 |
| 자율성 | 없음 | 독립적 의사결정 |

## 2-5.2 LLM 기반 에이전트에서의 목표 설정과 계획

### 계획 수립 패턴

#### 1. 사전 계획(Plan-and-Execute)

```python
from langgraph.prebuilt import create_react_agent

class PlanAndExecuteAgent:
    def __init__(self, planner_llm, executor_llm, tools):
        self.planner = planner_llm
        self.executor = create_react_agent(executor_llm, tools)

    def run(self, goal: str) -> str:
        # 계획 수립
        plan = self.planner.invoke(f"""
목표: {goal}

이 목표를 달성하기 위한 단계별 계획을 세우세요.
각 단계는 구체적이고 실행 가능해야 합니다.

형식:
Step 1: [행동]
Step 2: [행동]
...
""")

        # 단계별 실행
        results = {}
        for step in parse_steps(plan):
            result = self.executor.invoke({
                "messages": [{"role": "user", "content": step}]
            })
            results[step] = result

        # 결과 종합
        return self.synthesize(goal, results)
```

#### 2. 동적 재계획(Dynamic Replanning)

```python
def dynamic_replan(goal, initial_plan, execution_results, llm):
    prompt = f"""
목표: {goal}
원래 계획: {initial_plan}
실행 결과: {execution_results}

결과를 검토하고:
1. 목표가 달성되었으면 최종 답변을 제시하세요
2. 달성되지 않았으면 수정된 계획을 세우세요
"""
    return llm.invoke(prompt)
```

## 2-5.3 LLM 에이전트를 위한 메모리 구현 및 상태 관리

### 메모리 유형

```python
class AgentMemory:
    def __init__(self):
        # 단기 메모리 (현재 대화 컨텍스트)
        self.short_term: list[dict] = []

        # 장기 메모리 (벡터 DB 기반)
        self.long_term = VectorStore()

        # 에피소드 메모리 (과거 경험)
        self.episodic: list[dict] = []

    def add_to_short_term(self, message: dict):
        self.short_term.append(message)
        # 윈도우 크기 제한
        if len(self.short_term) > 20:
            # 오래된 메시지 요약 후 장기 메모리로 이동
            summary = summarize(self.short_term[:10])
            self.long_term.add(summary)
            self.short_term = self.short_term[10:]

    def add_episode(self, task: str, plan: str, 
                    result: str, success: bool):
        """과거 경험을 에피소드 메모리에 저장"""
        self.episodic.append({
            "task": task, "plan": plan,
            "result": result, "success": success
        })

    def recall_relevant(self, query: str, k: int = 5) -> list:
        """관련 기억 검색"""
        long_term_results = self.long_term.similarity_search(query, k=k)
        episodic_results = self.search_episodes(query, k=k)
        return long_term_results + episodic_results
```

### 상태 관리 (LangGraph 활용)

```python
from langgraph.graph import StateGraph
from typing import TypedDict, Annotated

class AgentState(TypedDict):
    messages: list           # 대화 히스토리
    plan: str                # 현재 계획
    current_step: int        # 현재 단계
    results: dict            # 중간 결과
    memory: list             # 관련 기억
    status: str              # running / completed / failed

graph = StateGraph(AgentState)
graph.add_node("plan", planning_node)
graph.add_node("execute", execution_node)
graph.add_node("reflect", reflection_node)
graph.add_node("replan", replanning_node)

# 조건부 엣지
graph.add_conditional_edges(
    "execute",
    should_continue,
    {
        "continue": "execute",    # 다음 단계 실행
        "reflect": "reflect",     # 결과 반성
        "complete": END,          # 완료
    }
)
```

## 2-5.4 LLM 기반 에이전트의 의사결정 및 행동 선택

### 도구 선택 전략

```python
def select_action(state: AgentState, available_tools: list) -> dict:
    """현재 상태에서 최적의 행동 선택"""
    prompt = f"""
현재 상태:
- 목표: {state['plan']}
- 진행 상황: Step {state['current_step']}
- 이전 결과: {state['results']}
- 관련 기억: {state['memory']}

사용 가능한 도구:
{format_tools(available_tools)}

다음 행동을 선택하세요:
1. 어떤 도구를 사용할지
2. 어떤 입력을 제공할지
3. 왜 이 행동이 최적인지
"""
    return parse_action(llm.invoke(prompt))
```

### 멀티 에이전트 협업

```python
class MultiAgentSystem:
    def __init__(self):
        self.researcher = Agent(role="연구자", tools=[search, read])
        self.analyst = Agent(role="분석가", tools=[calculate, visualize])
        self.writer = Agent(role="작성자", tools=[write, format])
        self.reviewer = Agent(role="검토자", tools=[evaluate, suggest])

    def collaborative_task(self, task: str) -> str:
        # 1. 연구자가 정보 수집
        research = self.researcher.run(f"조사: {task}")
        # 2. 분석가가 데이터 분석
        analysis = self.analyst.run(f"분석: {research}")
        # 3. 작성자가 보고서 작성
        draft = self.writer.run(f"작성: {analysis}")
        # 4. 검토자가 검토 및 수정 제안
        review = self.reviewer.run(f"검토: {draft}")
        # 5. 작성자가 최종본 완성
        final = self.writer.run(f"수정: {draft}\n피드백: {review}")
        return final
```

## 2-5.5 에이전틱 LLM 시스템에서의 학습과 적응

### 경험 기반 학습

```python
class LearningAgent:
    def learn_from_experience(self):
        """과거 에피소드에서 패턴 학습"""
        successful = [e for e in self.memory.episodic if e["success"]]
        failed = [e for e in self.memory.episodic if not e["success"]]

        lessons = self.llm.invoke(f"""
성공한 과업들: {successful[-5:]}
실패한 과업들: {failed[-5:]}

성공과 실패의 패턴을 분석하고, 
미래 과업을 더 잘 수행하기 위한 규칙을 도출하세요.
""")
        self.heuristics.update(parse_lessons(lessons))
```

## 2-5.6 LLM 기반 에이전틱 AI의 윤리적 고려 사항과 안전

### 안전 프레임워크

1. **행동 제한(Action Boundaries)**: 허용된 도구와 범위 명확히 정의
2. **감시(Monitoring)**: 모든 행동을 로깅하고 이상 탐지
3. **인간 감독(Human Oversight)**: 고위험 행동에 대한 승인 요구
4. **중단 메커니즘(Kill Switch)**: 언제든 에이전트 실행 중단 가능
5. **범위 제한(Scope Limitation)**: 에이전트의 자율성 범위 설정

```python
class SafetyGuard:
    def check_action(self, action: dict) -> tuple[bool, str]:
        # 허용된 도구인지 확인
        if action["tool"] not in self.allowed_tools:
            return False, f"도구 '{action['tool']}'은 허용되지 않음"

        # 위험한 행동인지 확인
        if self.is_destructive(action):
            return False, "파괴적 행동이 감지됨. 인간 승인 필요"

        # 비용 한도 확인
        if self.estimated_cost(action) > self.cost_limit:
            return False, f"비용 한도 초과"

        return True, "승인됨"
```

## 2-5.7 LLM을 사용하는 에이전틱 AI의 미래 전망

- **Autonomous Agents**: 최소한의 인간 개입으로 복잡한 과업 수행
- **Multi-Agent Systems**: 전문화된 에이전트들의 협업
- **Embodied Agents**: 물리적 환경과 상호작용하는 에이전트
- **Lifelong Learning**: 경험을 통한 지속적 능력 향상
- **Trustworthy Agents**: 투명하고 예측 가능한 행동 보장

## 2-5.8 요약

```{admonition} Chapter Summary
:class: important
- 에이전틱 AI는 **계획, 추론, 도구 사용, 메모리, 학습**을 통합한 자율 시스템
- **Plan-and-Execute**와 **동적 재계획**으로 복잡한 목표 달성
- **단기/장기/에피소드 메모리**로 컨텍스트와 경험 관리
- **멀티 에이전트 협업**으로 전문화된 역할 분담
- **안전 프레임워크**(행동 제한, 감시, 인간 감독, 중단 메커니즘)가 필수
```

## 2-5.9 LLM 패턴의 미래 방향과 개발

이 eBook에서 다룬 패턴들의 통합 방향:

```
CoT + ToT → 더 정교한 추론
    ↓
ReAct + ReWOO → 효율적인 도구 사용
    ↓
Reflection → 자기 개선 루프
    ↓
RAG + Graph RAG → 외부 지식 통합
    ↓
Agentic Patterns → 자율적 에이전트 시스템
```

### 핵심 논문

- Wang et al. (2024) - "A Survey on Large Language Model based Autonomous Agents"
- Xi et al. (2023) - "The Rise and Potential of Large Language Model Based Agents"
- Park et al. (2023) - "Generative Agents: Interactive Simulacra of Human Behavior"
