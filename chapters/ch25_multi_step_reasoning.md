# 1-6장: 자동 다단계 추리와 도구 사용

```{admonition} 핵심 요약
:class: tip
자동 다단계 추리(ART: Automatic Reasoning and Tool-use)는 LLM이 **복잡한 과업을
자동으로 하위 과업으로 분해**하고, 적절한 도구를 선택·실행하여 해결하는 통합 프레임워크이다.
```

## 1-6.1 복잡한 과업 분해를 위한 프롬프팅 설계

### 과업 분해(Task Decomposition) 패턴

```python
decomposition_prompt = """
복잡한 과업을 해결 가능한 하위 과업으로 분해하세요.
각 하위 과업은 독립적으로 실행 가능해야 합니다.

과업: {task}

분해 형식:
1. [하위 과업] - [필요한 도구] - [예상 입력]
2. [하위 과업] - [필요한 도구] - [예상 입력]
...

의존 관계:
- 과업 2는 과업 1의 결과가 필요
- 과업 3, 4는 병렬 실행 가능
"""
```

### 실전 예시: 경쟁사 분석 과업

```
원래 과업: "삼성전자와 애플의 2024년 스마트폰 시장 점유율을 비교 분석하세요"

분해 결과:
1. [삼성 시장 점유율 검색] - Search - "삼성전자 2024 스마트폰 시장점유율"
2. [애플 시장 점유율 검색] - Search - "애플 2024 스마트폰 시장점유율"
3. [전체 시장 규모 검색] - Search - "글로벌 스마트폰 시장 2024 규모"
4. [데이터 종합 및 비교] - Calculate + LLM - 1,2,3 결과 종합
5. [분석 보고서 작성] - LLM - 4 결과 기반 보고서

의존 관계: 1,2,3 → 병렬 실행 가능 / 4 → 1,2,3 결과 필요 / 5 → 4 결과 필요
```

### 분해 전략

| 전략 | 설명 | 적합한 과업 |
|------|------|-----------|
| 순차 분해 | 단계별로 순서대로 실행 | 이전 결과에 의존하는 과업 |
| 병렬 분해 | 독립적 하위 과업을 동시 실행 | 정보 수집형 과업 |
| 재귀 분해 | 하위 과업을 다시 분해 | 매우 복잡한 과업 |
| 조건 분해 | 중간 결과에 따라 다음 단계 결정 | 분기가 있는 과업 |

## 1-6.2 외부 도구 통합

### 도구 정의 및 레지스트리

```python
from dataclasses import dataclass
from typing import Callable

@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict
    function: Callable

class ToolRegistry:
    def __init__(self):
        self.tools: dict[str, ToolSpec] = {}

    def register(self, tool: ToolSpec):
        self.tools[tool.name] = tool

    def get_tool_descriptions(self) -> str:
        """LLM에게 제공할 도구 설명 생성"""
        descriptions = []
        for name, tool in self.tools.items():
            descriptions.append(
                f"- {name}: {tool.description}\n"
                f"  파라미터: {tool.parameters}"
            )
        return "\n".join(descriptions)

# 도구 등록
registry = ToolRegistry()
registry.register(ToolSpec(
    name="web_search",
    description="웹에서 최신 정보를 검색합니다",
    parameters={"query": "검색 쿼리 문자열"},
    function=search_web
))
registry.register(ToolSpec(
    name="python_exec",
    description="Python 코드를 실행하고 결과를 반환합니다",
    parameters={"code": "실행할 Python 코드"},
    function=execute_python
))
registry.register(ToolSpec(
    name="document_qa",
    description="문서에서 질문에 대한 답을 찾습니다",
    parameters={"document": "문서 내용", "question": "질문"},
    function=answer_from_document
))
```

### 도구 선택 프롬프트

```python
tool_selection_prompt = """
사용 가능한 도구:
{tool_descriptions}

현재 과업: {subtask}
이전 결과: {previous_results}

가장 적합한 도구를 선택하고 입력을 지정하세요.

선택 형식:
도구: [도구 이름]
입력: [도구 입력]
이유: [선택 이유]
"""
```

## 1-6.3 자동 도구 선택 및 사용 구현

### ART(Automatic Reasoning and Tool-use) 구현

```python
class AutoReasoningAgent:
    def __init__(self, llm, tool_registry: ToolRegistry):
        self.llm = llm
        self.tools = tool_registry

    def solve(self, task: str) -> str:
        # 1. 과업 분해
        subtasks = self.decompose(task)

        # 2. 실행 그래프 구성
        execution_plan = self.build_execution_graph(subtasks)

        # 3. 단계별 실행
        results = {}
        for batch in execution_plan.topological_order():
            for subtask in batch:
                # 도구 선택
                tool, input_data = self.select_tool(
                    subtask, results
                )
                # 도구 실행
                result = self.execute(tool, input_data)
                results[subtask.id] = result

        # 4. 최종 답변 종합
        return self.synthesize(task, results)

    def decompose(self, task: str) -> list:
        prompt = f"다음 과업을 하위 과업으로 분해하세요:\n{task}"
        response = self.llm.invoke(prompt)
        return parse_subtasks(response)

    def select_tool(self, subtask, previous_results) -> tuple:
        prompt = f"""
사용 가능한 도구: {self.tools.get_tool_descriptions()}
과업: {subtask.description}
이전 결과: {previous_results}

최적의 도구와 입력을 선택하세요.
"""
        response = self.llm.invoke(prompt)
        tool_name, input_data = parse_tool_selection(response)
        return self.tools.tools[tool_name], input_data

    def execute(self, tool: ToolSpec, input_data: str):
        try:
            return tool.function(input_data)
        except Exception as e:
            return f"오류: {str(e)}"

    def synthesize(self, task: str, results: dict) -> str:
        prompt = f"""
원래 과업: {task}
수집된 결과: {results}

모든 결과를 종합하여 최종 답변을 작성하세요.
"""
        return self.llm.invoke(prompt)
```

## 1-6.4 복잡한 문제 해결

### 예시: 연구 논문 서베이 자동화

```python
async def automated_survey(topic: str) -> str:
    agent = AutoReasoningAgent(llm=gpt4, tool_registry=registry)

    task = f"""
    '{topic}'에 대한 최신 연구 동향 서베이를 작성하세요:
    1. 주요 논문 5편을 찾으세요
    2. 각 논문의 핵심 기여를 요약하세요
    3. 논문 간 관계(인용, 발전 방향)를 분석하세요
    4. 현재 한계점과 미래 연구 방향을 정리하세요
    """

    return agent.solve(task)
```

## 1-6.5 다단계 추리와 도구 사용 평가

### 평가 차원

```python
def evaluate_multi_step(task, plan, execution_trace, final_answer, gold):
    metrics = {
        # 분해 품질
        "decomposition_quality": evaluate_decomposition(task, plan),

        # 도구 선택 정확도
        "tool_selection_accuracy": (
            sum(1 for step in execution_trace if step.tool_was_optimal)
            / len(execution_trace)
        ),

        # 실행 성공률
        "execution_success_rate": (
            sum(1 for step in execution_trace if not step.error)
            / len(execution_trace)
        ),

        # 최종 답변 정확도
        "answer_accuracy": compute_score(final_answer, gold),

        # 효율성 (불필요한 단계 비율)
        "efficiency": 1 - (count_unnecessary_steps(execution_trace) 
                          / len(execution_trace)),
    }
    return metrics
```

## 1-6.6 도전 과제와 미래 방향

### 현재 도전 과제

1. **분해의 적절성**: 과도한 분해는 비효율, 부족한 분해는 실패 유발
2. **도구 간 호환성**: 도구 출력이 다른 도구의 입력과 호환되지 않을 수 있음
3. **오류 전파**: 초기 단계의 오류가 후속 단계에 영향
4. **비용과 지연**: 다단계 실행에 따른 누적 비용

### 미래 방향

- **Tool Learning**: 새로운 도구의 사용법을 자동으로 학습
- **Tool Creation**: 필요한 도구가 없을 때 자동으로 생성(코드 작성)
- **Meta-Reasoning**: 언제 도구를 쓸지, 언제 내부 지식을 쓸지 자동 판단
- **Collaborative Agents**: 여러 전문 에이전트가 협력하여 복잡한 과업 해결

## 1-6.7 요약

```{admonition} Chapter Summary
:class: important
- 자동 다단계 추리는 **과업 분해 → 도구 선택 → 실행 → 종합**의 파이프라인
- 순차/병렬/재귀/조건 분해 전략을 과업 특성에 맞게 선택
- **도구 레지스트리**와 **자동 도구 선택** 메커니즘으로 유연한 도구 사용
- 분해 품질, 도구 선택 정확도, 실행 성공률, 최종 답변 정확도로 다면 평가
- 오류 전파와 비용 관리가 실전에서의 주요 과제
```

### 핵심 논문

- Paranjape et al. (2023) - "ART: Automatic multi-step Reasoning and Tool-use"
- Schick et al. (2023) - "Toolformer: Language Models Can Teach Themselves to Use Tools"
- Qin et al. (2023) - "Tool Learning with Foundation Models"
