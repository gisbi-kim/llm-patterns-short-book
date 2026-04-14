# 1-3장: 추리 및 실행(ReAct)

```{admonition} 핵심 요약
:class: tip
ReAct(Reasoning + Acting)는 LLM이 **추론(Thought)과 행동(Action)을 교차 수행**하여
외부 환경과 상호작용하면서 문제를 해결하는 프레임워크이다.
```

## 1-3.1 랭체인으로 ReAct 구현

### ReAct 패턴의 핵심

ReAct는 LLM의 추론 능력과 외부 도구 사용 능력을 결합한다.

```
Thought 1: 이 질문에 답하려면 최신 GDP 데이터가 필요하다.
Action 1: Search["한국 2024년 GDP"]
Observation 1: 한국의 2024년 GDP는 약 1.7조 달러...
Thought 2: GDP 데이터를 얻었다. 이제 인구로 나누어 1인당 GDP를 계산하자.
Action 2: Calculate[1.7조 / 5100만]
Observation 2: 약 33,333 달러
Thought 3: 계산이 완료되었다.
Action 3: Finish["한국의 1인당 GDP는 약 33,333달러입니다."]
```

### 기본 구현

```python
from langchain.agents import AgentType, initialize_agent
from langchain.tools import Tool
from langchain_openai import ChatOpenAI

# 도구 정의
tools = [
    Tool(
        name="Search",
        func=search_function,
        description="최신 정보를 검색할 때 사용합니다."
    ),
    Tool(
        name="Calculator",
        func=calculator_function,
        description="수학 계산이 필요할 때 사용합니다."
    ),
]

# ReAct 에이전트 초기화
llm = ChatOpenAI(model="gpt-4", temperature=0)
agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True
)

result = agent.run("한국의 1인당 GDP는 얼마인가요?")
```

### 1-3.1.1 ReAct 문서 저장소

ReAct에서 **검색 도구(Retriever)**를 활용한 QA 시스템:

```python
from langchain.document_loaders import TextLoader
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings
from langchain.tools.retriever import create_retriever_tool

# 문서 로드 및 벡터 저장소 생성
loader = TextLoader("knowledge_base.txt")
documents = loader.load()
vectorstore = FAISS.from_documents(documents, OpenAIEmbeddings())
retriever = vectorstore.as_retriever()

retriever_tool = create_retriever_tool(
    retriever,
    name="knowledge_search",
    description="내부 지식 베이스에서 정보를 검색합니다."
)
```

## 1-3.2 LCEL로 ReAct 에이전트 구축하기

LangChain Expression Language(LCEL)를 사용한 더 유연한 구현:

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.agents.format_scratchpad import format_to_openai_function_messages
from langchain.agents.output_parsers import OpenAIFunctionsAgentOutputParser

prompt = ChatPromptTemplate.from_messages([
    ("system", "당신은 도움이 되는 AI 어시스턴트입니다. "
               "주어진 도구를 활용하여 사용자의 질문에 답하세요."),
    ("user", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

llm_with_tools = llm.bind_functions(tools)

agent_chain = (
    {
        "input": lambda x: x["input"],
        "agent_scratchpad": lambda x: format_to_openai_function_messages(
            x["intermediate_steps"]
        ),
    }
    | prompt
    | llm_with_tools
    | OpenAIFunctionsAgentOutputParser()
)
```

### 1-3.2.1 ReActSingleInputOutputParser

ReAct 에이전트의 출력을 파싱하는 핵심 컴포넌트:

```python
from langchain.agents.output_parsers import ReActSingleInputOutputParser

parser = ReActSingleInputOutputParser()
# "Thought: ...\nAction: Search\nAction Input: query"
# → AgentAction(tool="Search", tool_input="query", log=...)

# "Thought: ...\nFinal Answer: 결과입니다"
# → AgentFinish(return_values={"output": "결과입니다"}, log=...)
```

### 1-3.2.2 AgentExecutor로 에이전트를 실행

```python
from langchain.agents import AgentExecutor

executor = AgentExecutor(
    agent=agent_chain,
    tools=tools,
    verbose=True,
    max_iterations=5,
    early_stopping_method="generate",
    handle_parsing_errors=True,
)

result = executor.invoke({"input": "OpenAI의 최신 모델은 무엇인가요?"})
```

## 1-3.3 과업을 완료하고 문제를 해결하기

### ReAct의 과업 해결 패턴

```
[단순 검색]
Thought → Action(Search) → Observation → Thought → Finish

[다단계 추론]
Thought → Action(Search) → Observation →
Thought → Action(Calculate) → Observation →
Thought → Finish

[오류 복구]
Thought → Action(Search) → Observation(실패) →
Thought(다른 접근) → Action(Search, 수정된 쿼리) → Observation(성공) →
Finish
```

### 실전 예시: 멀티 소스 정보 통합

```python
tools = [
    Tool(name="WebSearch", func=web_search, 
         description="웹에서 최신 정보 검색"),
    Tool(name="WikiSearch", func=wiki_search, 
         description="위키피디아에서 배경지식 검색"),
    Tool(name="Calculator", func=calculate, 
         description="수학적 계산 수행"),
]
```

## 1-3.4 ReAct의 성능 평가

### 벤치마크 결과

| 과업 | CoT | Act only | ReAct |
|------|-----|----------|-------|
| HotpotQA (EM) | 29.4 | 25.7 | **34.3** |
| FEVER (Accuracy) | 56.3 | 58.9 | **64.6** |
| ALFWorld (Success) | - | 45.0 | **71.0** |
| WebShop (Score) | - | 30.1 | **40.0** |

### ReAct가 우수한 이유

1. **근거 기반 행동**: 추론에 기반한 도구 사용으로 환각 감소
2. **추적 가능성**: 각 단계의 사고 과정이 명시적으로 기록
3. **오류 복구**: Observation을 통해 잘못된 추론을 교정 가능
4. **동적 계획**: 중간 결과에 따라 다음 행동을 유연하게 조정

## 1-3.5 안전, 제어, 윤리적 고려 사항

### 안전 제어 메커니즘

```python
class SafeAgentExecutor(AgentExecutor):
    """안전 장치가 포함된 에이전트 실행기"""

    blocked_actions = ["DeleteFile", "SendEmail", "ModifyDB"]
    max_cost_per_run = 1.0  # 달러

    def _should_continue(self, iterations, time_elapsed, **kwargs):
        if self.total_cost > self.max_cost_per_run:
            return False
        if kwargs.get("next_action") in self.blocked_actions:
            raise SecurityError("Blocked action attempted")
        return super()._should_continue(iterations, time_elapsed)
```

### 주요 고려사항

- **도구 권한 제한**: 에이전트가 접근할 수 있는 도구와 데이터의 범위 제한
- **Human-in-the-Loop**: 위험한 행동 전 사용자 확인 요구
- **감사 로그(Audit Log)**: 모든 Thought-Action-Observation을 로깅
- **비용 제한**: API 호출 횟수와 비용에 상한선 설정

## 1-3.6 한계 및 향후 방향

### 현재 한계

1. **반복적 실패 루프**: 같은 실수를 반복할 수 있음
2. **도구 의존성**: 적절한 도구가 없으면 성능 급감
3. **지연 시간**: 다단계 추론으로 응답 시간 증가
4. **비용**: 단일 쿼리 대비 여러 배의 API 호출

### 향후 방향

- **ReAct + Reflection**: 실패한 추론에서 학습하여 재시도
- **Tool Learning**: 새로운 도구 사용법을 자동으로 학습
- **Parallel ReAct**: 독립적인 Action들을 병렬로 실행
- **Efficient ReAct**: 불필요한 추론 단계를 줄이는 최적화

## 1-3.7 요약

```{admonition} Chapter Summary
:class: important
- ReAct는 **Reasoning(추론)과 Acting(행동)을 교차 수행**하는 프레임워크
- **Thought → Action → Observation** 사이클을 반복하여 과업 해결
- LangChain의 `AgentExecutor`와 LCEL로 쉽게 구현 가능
- HotpotQA, FEVER 등에서 CoT 단독 대비 큰 성능 향상
- **안전 제어**가 실전에서 필수
```

### 핵심 논문

- Yao et al. (2022) - "ReAct: Synergizing Reasoning and Acting in Language Models"
- Shinn et al. (2023) - "Reflexion: Language Agents with Verbal Reinforcement Learning"
