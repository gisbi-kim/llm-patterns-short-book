# 1-2장: 사고 트리(Tree-of-Thoughts) 프롬프팅

```{admonition} 핵심 요약
:class: tip
Tree-of-Thoughts(ToT)는 CoT를 확장하여, LLM이 **여러 추론 경로를 트리 구조로 탐색**하고
각 경로를 평가하여 최적의 해를 찾는 기법이다.
```

## 1-2.1 ToT 프롬프트 설계

### CoT에서 ToT로의 진화

CoT가 **단일 선형 추론 경로**를 따르는 반면, ToT는 **여러 가능한 추론 경로를 동시에 탐색**한다.

```
CoT:  질문 → 단계1 → 단계2 → 단계3 → 답

ToT:  질문 → 단계1a → 단계2a → 답a
           ↘ 단계1b → 단계2b → 답b (✓ 최적)
           ↘ 단계1c → (가지치기)
```

### 핵심 구성 요소

1. **사고 분해(Thought Decomposition)**: 문제를 중간 사고 단위로 분해
2. **사고 생성(Thought Generation)**: 각 단계에서 여러 후보 사고 생성
3. **상태 평가(State Evaluation)**: 각 부분 해(partial solution)의 품질 평가
4. **탐색 알고리즘(Search Algorithm)**: BFS 또는 DFS로 트리 탐색

### ToT 프롬프트 구조

```python
class TreeOfThoughts:
    def __init__(self, model, evaluator):
        self.model = model
        self.evaluator = evaluator

    def generate_thoughts(self, state: str, k: int = 3) -> list[str]:
        """현재 상태에서 k개의 후보 사고 생성"""
        prompt = f"""
현재 상태: {state}

다음 단계로 가능한 {k}가지 서로 다른 접근법을 제시하세요.
각 접근법은 독립적이고 구체적이어야 합니다.

접근법 1:
접근법 2:
접근법 3:
"""
        response = self.model.generate(prompt)
        return parse_thoughts(response)

    def evaluate_state(self, state: str) -> float:
        """현재 상태의 품질을 0~1 점수로 평가"""
        prompt = f"""
다음 추론 상태를 평가하세요:
{state}

이 추론이 올바른 답에 얼마나 가까운지 0~1 점수로 평가하세요.
- 1.0: 확실히 올바른 방향
- 0.5: 불확실
- 0.0: 확실히 잘못된 방향

점수:
"""
        response = self.model.generate(prompt)
        return float(parse_score(response))
```

## 1-2.2 탐색 전략

### BFS (너비 우선 탐색)

각 깊이(depth)에서 가장 유망한 상위 $b$개의 상태만 유지한다.

$$
S_{d+1} = \text{top-}b \left( \bigcup_{s \in S_d} \text{expand}(s) \right)
$$

```python
def bfs_search(self, initial_state: str, max_depth: int = 3, 
               beam_width: int = 3) -> str:
    """BFS 기반 ToT 탐색"""
    current_states = [initial_state]

    for depth in range(max_depth):
        all_candidates = []

        for state in current_states:
            thoughts = self.generate_thoughts(state)
            for thought in thoughts:
                new_state = state + "\n" + thought
                score = self.evaluate_state(new_state)
                all_candidates.append((new_state, score))

        # 상위 beam_width개만 유지
        all_candidates.sort(key=lambda x: x[1], reverse=True)
        current_states = [s for s, _ in all_candidates[:beam_width]]

    # 최종 답변 생성
    best_state = current_states[0]
    return self.generate_final_answer(best_state)
```

### DFS (깊이 우선 탐색)

유망한 경로를 끝까지 탐색하되, 평가 점수가 임계값 이하이면 **백트래킹(backtracking)**.

```python
def dfs_search(self, state: str, depth: int = 0, 
               max_depth: int = 3, threshold: float = 0.3) -> str:
    """DFS 기반 ToT 탐색 (백트래킹 포함)"""
    if depth >= max_depth:
        return self.generate_final_answer(state)

    thoughts = self.generate_thoughts(state)

    for thought in thoughts:
        new_state = state + "\n" + thought
        score = self.evaluate_state(new_state)

        if score >= threshold:  # 유망한 경우만 탐색
            result = self.dfs_search(new_state, depth + 1, 
                                     max_depth, threshold)
            if result is not None:
                return result

    return None  # 백트래킹
```

### BFS vs DFS 비교

| 기준 | BFS | DFS |
|------|-----|-----|
| 탐색 패턴 | 넓게 → 깊게 | 깊게 → 넓게 |
| 메모리 사용 | 높음 (beam 유지) | 낮음 |
| 최적해 보장 | 상대적으로 높음 | 낮음 (운에 의존) |
| API 호출 수 | 많음 | 적음~보통 |
| 적합한 문제 | 해의 공간이 넓은 문제 | 깊은 추론이 필요한 문제 |

## 1-2.3 프루닝과 평가

### 가지치기(Pruning) 전략

1. **점수 기반 프루닝**: 평가 점수가 임계값 미만이면 해당 경로 폐기
2. **다양성 기반 프루닝**: 유사한 경로 중 하나만 유지하여 탐색 다양성 확보
3. **자원 기반 프루닝**: API 호출 횟수나 토큰 예산에 따른 조기 종료

### LLM을 평가자로 활용

```python
evaluation_prompt = """
다음 문제에 대한 부분 해결책을 평가하세요:

문제: {problem}
현재 진행 상황: {partial_solution}

다음 기준으로 평가하세요:
1. 논리적 타당성 (0-3점)
2. 목표 달성 가능성 (0-3점)  
3. 효율성 (0-2점)
4. 완전성 (0-2점)

총점 (0-10):
평가 근거:
"""
```

## 1-2.4 다단계 문제를 해결하기 위해 ToT 적용

### 적용 사례: 24 게임

숫자 4개로 사칙연산을 사용하여 24를 만드는 문제.

```python
def solve_game_of_24(numbers: list[int]) -> str:
    """ToT로 24 게임 풀기"""
    tot = TreeOfThoughts(model=gpt4, evaluator=gpt4)
    initial_state = f"숫자: {numbers}, 목표: 24"
    return tot.bfs_search(
        initial_state=initial_state,
        max_depth=3,
        beam_width=5
    )
```

### 적용 사례: 창의적 글쓰기

```
단계 1: 3가지 플롯 아이디어 생성 → 평가 → 상위 1개 선택
단계 2: 선택된 플롯에 대해 3가지 전개 방향 → 평가 → 상위 1개 선택
단계 3: 선택된 전개에 대해 3가지 결말 → 평가 → 최종 선택
```

## 1-2.5 구현의 도전 과제

1. **비용 문제**: BFS with beam=3, depth=3이면 최소 27회 이상의 API 호출 필요
2. **평가의 신뢰성**: LLM 자체가 평가자인 경우 편향 가능성
3. **사고 단위의 적절한 크기**: 너무 작으면 비효율, 너무 크면 탐색 공간 부족
4. **종료 조건 설정**: 언제 탐색을 멈출 것인가

```{admonition} 비용 최적화 팁
:class: note
- 1단계에서는 저렴한 모델(GPT-3.5)로 후보 생성
- 평가 단계에서만 강력한 모델(GPT-4) 사용
- 캐싱을 통해 동일/유사 상태의 중복 평가 방지
```

## 1-2.6 미래 방향

- **Monte Carlo Tree Search (MCTS)** 통합: AlphaGo 방식의 탐색을 LLM에 적용
- **학습 가능한 평가자**: 별도의 value network 학습
- **적응형 탐색 깊이**: 문제 난이도에 따라 자동으로 탐색 깊이 조절
- **병렬 탐색**: 여러 경로를 동시에 탐색하여 지연 시간 감소

## 1-2.7 요약

```{admonition} Chapter Summary
:class: important
- ToT는 CoT의 **트리 구조 확장**으로, 여러 추론 경로를 동시에 탐색
- **BFS**(빔 서치)와 **DFS**(백트래킹) 두 가지 주요 탐색 전략
- **상태 평가**를 통한 가지치기로 탐색 효율 향상
- 복잡한 문제(24게임, 창의적 글쓰기 등)에서 CoT 대비 큰 성능 향상
- 실전에서는 **비용-성능 트레이드오프** 관리가 핵심
```

### 핵심 논문

- Yao et al. (2023) - "Tree of Thoughts: Deliberate Problem Solving with Large Language Models"
- Long (2023) - "Large Language Model Guided Tree-of-Thought"
