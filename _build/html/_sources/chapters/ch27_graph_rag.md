# 2-2장: 그래프 기반 RAG

```{admonition} 핵심 요약
:class: tip
Graph RAG는 전통적 벡터 기반 RAG를 **지식 그래프(Knowledge Graph)**와 결합하여,
엔티티 간 관계와 구조적 정보를 활용한 더 정확한 검색과 생성을 달성한다.
```

## 2-2.1 그래프 기반 지식 표현 개요

### 지식 그래프(Knowledge Graph)

엔티티(노드)와 관계(엣지)로 구조화된 지식 표현:

```
(GPT-4) --[developed_by]--> (OpenAI)
(GPT-4) --[is_a]--> (LLM)
(GPT-4) --[uses]--> (Transformer)
(Transformer) --[proposed_in]--> (Attention Is All You Need)
```

### 트리플(Triple) 구조

$$
\text{Knowledge Graph} = \{(h, r, t) | h \in E, r \in R, t \in E\}
$$

- $h$: head entity (주어)
- $r$: relation (관계)
- $t$: tail entity (목적어)

### LLM을 활용한 지식 그래프 구축

```python
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_core.documents import Document

llm_transformer = LLMGraphTransformer(llm=ChatOpenAI(model="gpt-4"))

documents = [Document(page_content="""
트랜스포머는 Vaswani et al.이 2017년에 제안했다.
BERT는 트랜스포머의 인코더를 사용하며, Google이 개발했다.
GPT는 트랜스포머의 디코더를 사용하며, OpenAI가 개발했다.
""")]

graph_documents = llm_transformer.convert_to_graph_documents(documents)

# 결과: 노드와 엣지 목록
for node in graph_documents[0].nodes:
    print(f"Node: {node.id} ({node.type})")
for rel in graph_documents[0].relationships:
    print(f"Edge: {rel.source.id} --[{rel.type}]--> {rel.target.id}")
```

## 2-2.2 그래프 기반 RAG 아키텍처 설계

### 하이브리드 RAG 아키텍처

```
[사용자 질문]
    ↓
[1. 엔티티 추출] → 질문에서 핵심 엔티티 식별
    ↓
[2a. 벡터 검색]  → 유사 문서 검색 (기존 RAG)
[2b. 그래프 검색] → 관련 엔티티/관계 탐색 (Graph RAG)
    ↓
[3. 결과 통합] → 벡터 + 그래프 결과 결합
    ↓
[4. 생성] → 통합된 컨텍스트로 답변 생성
```

### Neo4j 기반 구현

```python
from langchain_community.graphs import Neo4jGraph
from langchain.chains import GraphCypherQAChain

# Neo4j 연결
graph = Neo4jGraph(
    url="bolt://localhost:7687",
    username="neo4j",
    password="password"
)

# 그래프 QA 체인
chain = GraphCypherQAChain.from_llm(
    llm=ChatOpenAI(model="gpt-4"),
    graph=graph,
    verbose=True
)

# LLM이 자연어 질문 → Cypher 쿼리 → 그래프 검색 → 답변 생성
result = chain.run("GPT-4를 개발한 회사와 그 회사의 다른 모델들은?")
```

### LLM이 생성하는 Cypher 쿼리 예시

```cypher
MATCH (m:Model {name: 'GPT-4'})-[:DEVELOPED_BY]->(c:Company)
MATCH (c)-[:DEVELOPED]->(other:Model)
RETURN c.name AS company, collect(other.name) AS models
```

## 2-2.3 그래프 임베딩을 활용한 검색 성능 향상

### 그래프 임베딩(Graph Embedding)

노드와 엣지를 벡터 공간에 매핑하여 유사도 검색 가능:

$$
\text{TransE}: \mathbf{h} + \mathbf{r} \approx \mathbf{t}
$$

```python
# Node2Vec으로 그래프 임베딩 생성
from node2vec import Node2Vec
import networkx as nx

G = nx.Graph()
# 그래프 구축...
node2vec = Node2Vec(G, dimensions=128, walk_length=30, num_walks=200)
model = node2vec.fit(window=10, min_count=1)

# 노드 유사도 검색
similar_nodes = model.wv.most_similar("GPT-4", topn=5)
```

### 텍스트 + 그래프 임베딩 결합

```python
def hybrid_embedding(text: str, entity: str, 
                     text_model, graph_model, alpha=0.7):
    """텍스트와 그래프 임베딩의 가중 결합"""
    text_emb = text_model.encode(text)
    graph_emb = graph_model.wv[entity]

    # 차원 정렬 (프로젝션)
    graph_emb_projected = projection_layer(graph_emb)

    return alpha * text_emb + (1 - alpha) * graph_emb_projected
```

## 2-2.4 그래프 구조를 사용한 질의 확장과 생성 통합

### 질의 확장 (Query Expansion)

그래프의 이웃 관계를 활용하여 검색 범위 확대:

```python
def graph_query_expansion(question: str, graph, llm) -> list[str]:
    # 1. 질문에서 엔티티 추출
    entities = extract_entities(question, llm)

    # 2. 그래프에서 관련 엔티티 탐색 (1-hop, 2-hop)
    expanded_entities = set()
    for entity in entities:
        neighbors = graph.get_neighbors(entity, max_hops=2)
        expanded_entities.update(neighbors)

    # 3. 확장된 엔티티로 추가 질의 생성
    expanded_queries = [
        f"{question} {entity}" for entity in expanded_entities
    ]
    return expanded_queries
```

### 컨텍스트 그래프 구성

```python
def build_context_subgraph(question, entities, graph, max_depth=2):
    """질문 관련 서브그래프를 컨텍스트로 구성"""
    subgraph_triples = []

    for entity in entities:
        # BFS로 관련 트리플 수집
        triples = graph.bfs_triples(entity, max_depth=max_depth)
        subgraph_triples.extend(triples)

    # 트리플을 자연어로 변환
    context = "\n".join(
        f"- {h}는 {r} 관계로 {t}와 연결됨"
        for h, r, t in subgraph_triples
    )
    return context
```

## 2-2.5 그래프 RAG 활용 사례

| 도메인 | 활용 | 이점 |
|--------|------|------|
| 의학/바이오 | 약물-질병-유전자 관계 검색 | 다중 관계 추론 |
| 법률 | 판례-법조문-개념 연결 | 구조적 근거 제시 |
| 기업 지식관리 | 프로젝트-인력-기술 매핑 | 조직 내 지식 탐색 |
| 학술 연구 | 논문-저자-주제 네트워크 | 연구 동향 파악 |

## 2-2.6 그래프 기반 RAG의 과제와 해결 방안

### 주요 과제

1. **그래프 구축 비용**: 지식 그래프 생성 및 유지 관리 비용
2. **불완전성**: 그래프에 누락된 관계 존재
3. **스케일링**: 대규모 그래프에서의 검색 효율
4. **동적 업데이트**: 새로운 정보 반영

### 해결 방안

- **LLM 기반 자동 그래프 구축**: LLM으로 텍스트에서 트리플 자동 추출
- **그래프 완성(Graph Completion)**: 누락된 관계 예측
- **증분 업데이트**: 새 문서 추가 시 그래프 증분 갱신
- **하이브리드 검색**: 그래프가 부족한 부분은 벡터 검색으로 보완

## 2-2.7 요약

```{admonition} Chapter Summary
:class: important
- Graph RAG는 **벡터 검색 + 지식 그래프**를 결합한 하이브리드 접근
- 엔티티 간 **관계와 구조적 정보**를 활용하여 더 정확한 검색/생성 가능
- Neo4j + LLM으로 **자연어 → Cypher 쿼리** 변환 자동화
- 그래프 임베딩(TransE, Node2Vec)으로 유사도 기반 그래프 검색
- 의학, 법률, 학술 등 **관계가 중요한 도메인**에서 특히 효과적
```

### 핵심 논문

- Edge et al. (2024) - "From Local to Global: A Graph RAG Approach to Query-Focused Summarization"
- Pan et al. (2024) - "Unifying Large Language Models and Knowledge Graphs: A Roadmap"
