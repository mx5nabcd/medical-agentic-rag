"""시스템 1의 보충 검색과 선택지 확률 보정."""
from typing import Optional, Any, List

from config import RAGConfig, default_config
from retriever import MedRAGRetriever
from schema import Stage2Output, Stage3Output, RAGReport, RetrievedDocument
from stages.option_scoring import score_options
from stages.stage1_dual_expert import DualExpertGenerator


class OptionRefiner:
    """보충 문헌을 검색한 뒤 두 시스템에서 공통으로 쓰는 선택 규칙을 적용한다."""

    def __init__(
        self,
        config: Optional[RAGConfig] = None,
        retriever: Optional[Any] = None,
        llm_engine: Optional[Any] = None
    ):
        self.config = config or default_config
        self.retriever = retriever
        self.llm_engine = llm_engine

    def retrieve_supplementary_docs(self, queries: List[str]) -> List[RetrievedDocument]:
        """Stage 2 K=2 타겟 쿼리로 보충 문서(D_new) 검색"""
        if self.retriever is None:
            raise RuntimeError("[치명적 오류] Stage 3 보충 검색을 위한 retriever가 주입되지 않았습니다! (더미 문서 사용 금지)")

        all_docs: List[RetrievedDocument] = []
        for q in queries:
            docs = self.retriever.retrieve_and_rerank(
                query=q,
                top_k=self.config.supplementary_docs_per_query
            )
            all_docs.extend(docs)

        # 중복 제거 및 리랭커 점수 기준 내림차순 정렬 (가장 관련성 높은 핵심 근거 문헌을 상위에 배치)
        seen_ids = set()
        unique_docs = []
        for d in all_docs:
            if d.doc_id not in seen_ids:
                seen_ids.add(d.doc_id)
                unique_docs.append(d)
        unique_docs.sort(key=lambda d: getattr(d, "score", 0.0), reverse=True)

        return unique_docs

    def run(self, stage2_data: Stage2Output) -> Stage3Output:
        if stage2_data.diagnosis.early_exit:
            return Stage3Output(stage2_data=stage2_data, r_rag_updated=stage2_data.stage1_data.r_rag)

        query = stage2_data.stage1_data.query
        queries = stage2_data.diagnosis.conflict_queries
        supp_docs = self.retrieve_supplementary_docs(queries)
        if not supp_docs:
            raise RuntimeError(f"Stage 3 보충 검색 결과가 없습니다: {queries}")
        if self.llm_engine is None:
            raise RuntimeError("Stage 3에 Qwen 서빙 클라이언트가 필요합니다.")

        decision = score_options(query, supp_docs, self.llm_engine)
        evidence_choice = decision.choice

        # 선택을 마친 뒤 기록용 설명을 생성한다. 이 설명은 확률 계산에 사용하지 않는다.
        choice_text = query.options.get(evidence_choice, "")
        supp_context = MedRAGRetriever.format_for_prompt(supp_docs)
        q_formatted = DualExpertGenerator.format_question_with_options(query)

        evidence_prompt = (
            "You are a clinical expert analyzing medical evidence.\n"
            f"Question:\n{q_formatted}\n\n"
            f"Retrieved Medical Evidence:\n{supp_context}\n\n"
            f"Task: Objectively evaluate the clinical evidence regarding Option ({evidence_choice}) {choice_text} against the patient presentation. "
            "Analyze the physiological mechanisms and verified medical literature to assess whether this option is clinically indicated, and contrast it with competing alternatives.\n\n"
            "Output Format:\n"
            "Clinical Evidence Analysis: <Comprehensive clinical reasoning directly derived from the retrieved evidence>"
        )

        synthesis_text = self.llm_engine.generate(evidence_prompt).strip()
        if "Clinical Evidence Analysis:" in synthesis_text:
            synthesis_text = synthesis_text.split("Clinical Evidence Analysis:", 1)[1].strip()

        report = RAGReport(
            expert_type="RAG_option_ratio",
            final_choice=evidence_choice,
            diagnosis=f"({evidence_choice}) {choice_text}",
            reasoning_chain=synthesis_text,
            cited_evidences=[f"{d.doc_id} ({d.title}): {d.content[:100]}..." for d in supp_docs],
            retrieved_docs=supp_docs,
            search_query="; ".join(queries),
        )
        return Stage3Output(
            stage2_data=stage2_data,
            supplementary_docs=supp_docs,
            r_rag_updated=report,
            decision=decision,
        )
