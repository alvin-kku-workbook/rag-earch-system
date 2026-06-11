# 영화 관계 기반 Hybrid RAG + Graph RAG 검색 시스템

이 프로젝트는 한국 유명 영화와 해외 유명 영화를 함께 사용해 영화, 배우, 감독, 제작사의 관계를 활용하는 LangChain 기반 RAG 시스템입니다. CSV와 마크다운 문서를 적재하고, Recursive Splitter와 Token Splitter를 비교한 뒤 Dense, Sparse, Hybrid, MMR 검색을 실험합니다. 또한 영화 관계 데이터를 그래프로 구성해 Vector RAG, Hybrid RAG, Graph RAG의 답변 차이를 비교합니다.

## 프로젝트 구조

```text
data/                  원본 CSV, 마크다운 노트, 웹 소스 목록
ingestion/             Document Loader와 Splitter 비교
retrieval/             Dense, Sparse, Hybrid, MMR 검색
chains/                RAG 답변 생성
graph/                 Knowledge Graph 구축, Graph QA, 시각화
evaluation/            테스트셋, Ragas 평가, 비교 실험
ui/                    Streamlit 비교 UI
scripts/               전체 점검용 실행 스크립트
```

## 설치 방법

```bash
uv sync
```

`.env.example`을 참고해 `.env`를 만들고 OpenAI API 키를 설정해야 Dense 검색, Hybrid 검색, Ragas 입력 생성, RAG 답변 생성이 실행됩니다. Graph RAG 비교는 NetworkX 기반 그래프를 사용합니다.

## 실행 방법

문서 적재와 splitter 비교를 확인합니다.

```bash
uv run python -m scripts.build_movie_dataset
```

위 명령은 `data/movie_seed_pages.csv`에 있는 한국/해외 영화 목록을 기준으로 Wikipedia 공개 페이지에서 영화 정보를 다시 수집해 `data/movie_catalog.csv`를 생성합니다.

```bash
uv run python -m evaluation.compare_splitters
```

Dense, Sparse, Hybrid, MMR 검색 결과를 비교합니다.

```bash
uv run python -m evaluation.compare_retrievers
```

Vector RAG, Hybrid RAG, Graph RAG 답변을 같은 질문 8개로 비교합니다.

```bash
uv run python -m evaluation.compare_systems
```


```bash
uv run python -m evaluation.ragas_eval
```

Streamlit UI는 다음 명령으로 실행합니다.

```bash
uv run streamlit run ui/app.py
```