"""
전역 환경설정 및 하이퍼파라미터 관리 모듈
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

INDEX_ROOT = Path(__file__).resolve().parent / "indexes"


def index_path(corpus: str) -> str:
    configured = os.environ.get(f"{corpus.upper()}_INDEX_PATH")
    return str(Path(configured).expanduser() if configured else INDEX_ROOT / f"{corpus}_pyserini")


@dataclass
class RAGConfig:
    textbooks_index_path: str = field(default_factory=lambda: index_path("textbooks"))
    pubmed_index_path: str = field(default_factory=lambda: index_path("pubmed"))
    statpearls_index_path: str = field(default_factory=lambda: index_path("statpearls"))

    # 2. 리랭커 및 LLM 모델 설정
    reranker_model_name: str = field(default_factory=lambda: os.getenv("MEDCPT_RERANKER", "ncbi/MedCPT-Cross-Encoder"))
    default_llm_model: str = "Qwen/Qwen3-8B"
    device: str = "cuda"  # "cuda" or "cpu"
    
    # 3. Stage 1 (1차 검색) 하이퍼파라미터
    bm25_candidate_k_per_corpus: int = 32  # 각 코퍼스당 32개 추출 후 MedCPT로 통합 리랭킹
    rerank_top_k: int = 4                  # MedCPT 리랭킹 후 최종 선별 문서 수 (Top-4개)
    use_corpus: str = "medical"            # Textbooks, StatPearls, PubMed
    
    # 4. Stage 2 (갈등 진단) 하이퍼파라미터
    num_conflict_queries: int = 2  # 생성할 보충 검색 쿼리 수 (K=2, MA-RAG Table 9 최적화)
    early_exit_enabled: bool = False # 갈등 없을 시 조기 종료 비활성화 (100% Full Pipeline 완주 원칙)
    early_exit_score_threshold: float = 8.5 # 조기 종료 품질 임계치 (tau)
    early_exit_entropy_threshold: float = 0.35 # 조기 종료 엔트로피 임계치 (이 값 이하 시 고확신)
    
    # 5. Stage 3 (보충 RAG & 대비 해독) 하이퍼파라미터
    supplementary_docs_per_query: int = 2  # 쿼리당 보충 문서 수 (2개 질의로 최대 4개)
    tau_pos: float = 0.05          # 생성 응답 퍼플렉서티 감소율 임계값 (Relevant Context 강화)
    tau_neg: float = -0.08         # 생성 응답 퍼플렉서티 감소율 임계값 (Noisy Context 억제, D2 MedQA-Llama 기준)
    alpha_pos: float = 1.0         # Positive Contrastive Decoding 강도 계수
    alpha_neg: float = 0.1         # Negative Contrastive Decoding 강도 계수
    
    # 6. Stage 4 (Consensus Judge) 하이퍼파라미터
    weight_correctness: float = 0.6  # 정확성 가중치
    weight_completeness: float = 0.2 # 완결성 가중치
    weight_safety: float = 0.2       # 안전성 가중치
    judge_temperature: float = 0.3   # Judge 프롬프트 생성 온도
    softmax_temperature: float = 2.0 # CAMEC Eq. 13 소프트맥스 온도

# 기본 전역 인스턴스
default_config = RAGConfig()

