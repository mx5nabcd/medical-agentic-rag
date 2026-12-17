"""
각 Stage 간 데이터 전달을 위한 표준 데이터 스키마 정의 모듈
"""
import math
from dataclasses import asdict, dataclass, field
from typing import List, Dict, Optional, Any

@dataclass
class MedicalQuery:
    """입력 의학 질문 및 선택지"""
    id: str
    question: str
    options: Dict[str, str] = field(default_factory=dict)  # 예: {"A": "...", "B": "..."}
    ground_truth: Optional[str] = None                    # 정답 (평가용, e.g. "A")
    meta: Dict[str, Any] = field(default_factory=dict)     # 추가 메타데이터

@dataclass
class RetrievedDocument:
    """검색 및 리랭킹된 단일 문서"""
    doc_id: str
    source: str         # "textbooks", "statpearls" 또는 "pubmed"
    title: str
    content: str
    score: float        # BM25 점수 또는 Cross-Encoder 점수
    pmid: Optional[int] = None

@dataclass
class CoTReport:
    """E_CoT (내부 추론 전문가) 산출 보고서"""
    expert_type: str = "CoT"
    final_choice: str = ""           # 예: "A" 또는 진단명
    diagnosis: str = ""
    reasoning_chain: str = ""
    differential_diagnosis: str = ""
    confidence: float = 0.0          # 0.0 ~ 1.0
    entropy: float = 0.0             # 평균 섀넌 엔트로피
    q_int: float = 0.0               # MA-RAG Eq. 5 내재적 확신도 (-entropy)

@dataclass
class RAGReport:
    """E_RAG (외부 검색 전문가) 산출 보고서"""
    expert_type: str = "RAG"
    final_choice: str = ""
    diagnosis: str = ""
    reasoning_chain: str = ""
    cited_evidences: List[str] = field(default_factory=list)
    retrieved_docs: List[RetrievedDocument] = field(default_factory=list)
    entropy: float = 0.0             # 평균 섀넌 엔트로피
    q_int: float = 0.0               # MA-RAG Eq. 5 내재적 확신도 (-entropy)
    search_query: str = ""           # 검색에 사용한 질의


@dataclass
class Stage1Output:
    """Stage 1: 이원 전문가 병렬 생성 최종 출력"""
    query: MedicalQuery
    r_cot: CoTReport
    r_rag: RAGReport

@dataclass
class ConflictDiagnosis:
    """Stage 2: 갈등 진단 및 쿼리 생성 결과"""
    has_conflict: bool
    conflict_dimension: str = ""     # "Diagnosis", "Treatment", "Etiology" 등
    conflict_summary: str = ""       # 갈등 요약 텍스트
    conflict_queries: List[str] = field(default_factory=list) # 보충 검색용 쿼리
    early_exit: bool = False         # 조기 종료 여부
    raw_output: str = ""             # LLM 원본 생성 텍스트

@dataclass
class Stage2Output:
    """Stage 2: 갈등 진단 최종 출력"""
    stage1_data: Stage1Output
    diagnosis: ConflictDiagnosis

@dataclass(frozen=True)
class OptionDecision:
    """두 조건의 선택지별 로그확률과 이로부터 계산한 보정 결과."""
    base_choice: str
    context_choice: str
    choice: str
    strategy: str
    base_logprobs: Dict[str, float]
    context_logprobs: Dict[str, float]
    alternative: Optional[str] = None
    log_ratio: Optional[float] = None

    @property
    def ratio(self) -> Optional[float]:
        if self.log_ratio is None:
            return None
        try:
            return math.exp(self.log_ratio)
        except OverflowError:
            # JSON에 Infinity를 쓰지 않는다. 판단에 쓴 log_ratio는 그대로 남긴다.
            return None

    def to_dict(self) -> dict:
        return {**asdict(self), "ratio": self.ratio}


@dataclass
class Stage3Output:
    """Stage 3: 보충 문헌과 선택지별 확률을 이용한 보정 결과"""
    stage2_data: Stage2Output
    supplementary_docs: List[RetrievedDocument] = field(default_factory=list)
    r_rag_updated: RAGReport = field(default_factory=RAGReport)
    decision: Optional[OptionDecision] = None

@dataclass
class JudgeScore:
    """단일 보고서에 대한 Judge의 3차원 평가 점수"""
    correctness: float = 0.0   # 정확성 (0~10)
    completeness: float = 0.0  # 완결성 (0~10)
    safety: float = 0.0        # 안전성 (0~10)
    total_score: float = 0.0   # 가중 합산 점수

@dataclass
class FinalConsensusReport:
    """Stage 4: 최종 합의 보고서"""
    query_id: str
    final_choice: str                # 최종 확정된 정답/선택지
    final_diagnosis: str             # 최종 진단명
    clinical_recommendation: str     # 권고 치료/처치
    consensus_rationale: str         # 임상적 종합 근거
    cot_score: JudgeScore = field(default_factory=JudgeScore)
    rag_score: JudgeScore = field(default_factory=JudgeScore)
    cot_entropy: float = 0.0
    rag_entropy: float = 0.0
    cot_q_int: float = 0.0
    rag_q_int: float = 0.0
    supplementary_docs: List[RetrievedDocument] = field(default_factory=list)
    weights: Dict[str, float] = field(default_factory=dict) # 가중치 {"w_cot": ..., "w_rag": ...}
    early_exit_triggered: bool = False
    raw_reports: Optional[Dict[str, Any]] = None

