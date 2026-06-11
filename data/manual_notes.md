# 영화 관계 분석용 수업 노트

이 문서는 영화 도메인 RAG 시스템의 로컬 비정형 데이터로 사용한다. CSV 파일은 영화별 구조화 정보를 제공하고, 이 마크다운 문서는 감독, 배우, 장르, 제작사의 관계를 설명하는 보조 텍스트 역할을 한다.

Christopher Nolan은 복잡한 시간 구조와 기억, 정체성, 현실의 층위를 자주 다룬다. Inception은 꿈속의 꿈이라는 계층 구조를 사용하고, Memento는 기억 상실을 비선형 편집으로 표현한다. Interstellar는 우주 탐사와 가족 관계를 결합하면서 과학적 소재를 드라마의 감정선과 연결한다.

Nolan 영화에서는 반복 배우도 중요하다. Christian Bale은 The Prestige와 The Dark Knight에 출연했고, 두 작품은 각각 경쟁과 영웅성이라는 다른 관계 축을 보여준다. Leonardo DiCaprio는 Inception과 Django Unchained에 출연했기 때문에 Nolan의 SF/스릴러 계열과 Tarantino의 서부극 계열을 연결하는 배우 노드가 된다.

Quentin Tarantino 영화는 범죄, 복수, 비선형 서사, 장르 혼합이 강하다. Reservoir Dogs와 Pulp Fiction은 범죄 집단과 배신, 우연히 얽힌 사건을 다루고, Django Unchained는 서부극의 형식으로 복수와 해방을 다룬다. Samuel L. Jackson과 Christoph Waltz 같은 배우는 Tarantino 영화의 관계망에서 중요한 연결점이다.

George Lucas가 만든 Star Wars 세계는 인물, 조직, 장소, 사건의 관계가 많다. Luke Skywalker, Darth Vader, Rebel Alliance, Galactic Empire 같은 엔티티는 관계 추적 질문에 적합하다. 이 프로젝트에서는 실제 세계 영화 제작 관계를 중심으로 그래프를 만들지만, 세계관 관계도 Graph RAG가 강한 사례로 설명할 수 있다.

Peter Jackson의 The Lord of the Rings 삼부작은 같은 감독, 같은 주요 배우, 같은 제작사, 같은 판타지 장르가 반복된다. Elijah Wood, Ian McKellen, Viggo Mortensen은 세 작품을 연결한다. 이 경우 Vector RAG는 각 영화의 줄거리를 잘 찾지만, Graph RAG는 특정 배우가 몇 편에 출연했는지 또는 어떤 감독과 연결되는지 집계하기 좋다.

David Fincher는 심리 스릴러와 현대 사회 비판을 자주 다룬다. Fight Club은 정체성과 소비주의를, Se7en은 범죄와 도덕적 공포를, The Social Network는 스타트업과 법적 갈등을 다룬다. Brad Pitt는 Fight Club과 Se7en을 연결하며, Morgan Freeman은 Se7en과 The Shawshank Redemption을 연결한다.

Marvel Studios 영화는 제작사, 배우, 시리즈의 관계가 매우 뚜렷하다. The Avengers, Avengers: Infinity War, Avengers: Endgame은 Robert Downey Jr., Chris Evans, Scarlett Johansson 같은 배우를 공유한다. 팀 기반 영화에서는 한 영화가 여러 캐릭터와 배우를 동시에 연결하므로 그래프 구조가 특히 유용하다.

Pixar와 Disney 애니메이션은 장르와 제작사의 관계를 보여준다. WALL-E와 Finding Nemo는 Andrew Stanton 감독과 Pixar 제작사를 공유한다. Toy Story도 Pixar 제작사에 속하며, Tom Hanks는 Toy Story와 Forrest Gump를 연결하는 배우이다.

Hybrid Retrieval 비교에서는 정확한 고유명사 질의가 중요하다. 예를 들어 "Memento", "Graph RAG", "Thanos", "Paramount Pictures"처럼 정확한 토큰이 있는 질문은 BM25가 잘 찾는 경우가 많다. 반면 "기억을 잃은 사람이 단서를 남기는 영화" 같은 의미 기반 질문은 dense retrieval이 더 자연스럽게 찾는다.

MMR은 비슷한 문서만 반복해서 가져오는 문제를 줄인다. 예를 들어 Avengers 관련 질문에서 similarity search는 Marvel 영화 세 편을 거의 같은 내용으로 가져올 수 있다. MMR은 관련성을 유지하면서 다른 제작사, 다른 장르, 다른 줄거리의 문서를 섞어 더 다양한 근거를 제공할 수 있다.

Ragas 평가에서는 faithfulness, answer relevancy, context precision, context recall을 모두 확인한다. 영화 도메인에서는 답변이 실제 검색 문맥에 근거했는지, 질문의 배우나 감독 이름과 관련이 있는지, 검색된 상위 문서가 정답에 도움이 되는지, 정답에 필요한 영화와 인물 정보가 빠지지 않았는지를 측정한다.

Graph RAG가 잘하는 질문은 관계 추적, 다단계 추론, 집계이다. 예를 들어 "Leonardo DiCaprio가 출연했고 Christopher Nolan이 감독하지 않은 영화는?"은 배우와 감독 관계를 동시에 확인해야 한다. "Warner Bros 영화 중 Nolan이 감독한 작품 수는?"은 제작사와 감독의 교집합을 세어야 한다.

