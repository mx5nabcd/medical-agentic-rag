"""단일 Qwen3-8B 의료 에이전틱 RAG 평가. 문항별 응답과 결과를 기록한다."""
import io
import os
import sys
import json
import argparse
import urllib.request
import urllib.error
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Dict, Any, Optional, List

from config import default_config
from schema import MedicalQuery, Stage1Output, FinalConsensusReport
from retriever import MedRAGRetriever
from stages.stage1_dual_expert import DualExpertGenerator
from stages.stage2_conflict import ConflictDiagnoser
from stages.stage3_consensus import UnifiedConsensusSynthesizer
from stages.stage3_contrastive import ContrastiveRefiner
from stages.stage4_consensus import ConsensusJudge


# ==========================================
# 0. 터미널 및 파일 실시간 동시 로거 (DualLogger - 스레드별 원자적 출력 지원)
# ==========================================
class DualLogger:
    """터미널 stdout 출력과 파일(cmd_log)을 동시에 실시간 기록하며,
    스레드별 버퍼링을 지원하여 병렬 실행 시 문제 단위 원자적(Atomic) 일괄 출력을 보장하는 로거"""
    def __init__(self, filepath: str):
        self.terminal = sys.stdout
        self.log_file = open(filepath, "a", encoding="utf-8")
        self._local = threading.local()
        self._lock = threading.Lock()

    def start_buffering(self):
        """현재 스레드 전용 메모리 버퍼 생성 (이후 print는 이 버퍼에만 격리 수집)"""
        self._local.buffer = io.StringIO()

    def stop_buffering(self) -> str:
        """현재 스레드의 버퍼링을 종료하고 수집된 텍스트 반환"""
        buf = getattr(self._local, "buffer", None)
        if buf is not None:
            content = buf.getvalue()
            self._local.buffer = None
            return content
        return ""

    def write_atomic(self, message: str):
        """전역 락을 획득하여 터미널과 파일에 문제 전체 출력을 단 한 번에 원자적(Atomic)으로 일괄 출력"""
        with self._lock:
            self.terminal.write(message)
            self.terminal.flush()
            self.log_file.write(message)
            self.log_file.flush()

    def write(self, message: str):
        buf = getattr(self._local, "buffer", None)
        if buf is not None:
            buf.write(message)
        else:
            with self._lock:
                self.terminal.write(message)
                self.log_file.write(message)
                self.log_file.flush()

    def flush(self):
        buf = getattr(self._local, "buffer", None)
        if buf is None:
            with self._lock:
                self.terminal.flush()
                self.log_file.flush()

    def isatty(self):
        return getattr(self.terminal, "isatty", lambda: False)()


# vLLM의 OpenAI 호환 REST API를 사용한다. 토큰 수는 각 문항을 처리하는 스레드별로 집계한다.
class SimpleVLLMEngine(threading.local):
    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-8B",
        host: str = "http://localhost:8000",
        temperature: float = 0.0,
        max_tokens: int = 2048
    ):
        self.model_name = model_name
        self.url = f"{host.rstrip('/')}/v1/chat/completions"
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.prompt_tokens_used = 0
        self.eval_tokens_used = 0

    def reset_token_counts(self):
        self.prompt_tokens_used = 0
        self.eval_tokens_used = 0

    def get_token_counts(self):
        return self.prompt_tokens_used, self.eval_tokens_used

    def generate(self, prompt: Any) -> str:
        """vLLM /v1/chat/completions REST API를 호출하여 텍스트 생성 (단일 문자열 또는 messages 리스트 지원)"""
        messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens
        }
        if "qwen" in self.model_name.lower():
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.url,
            data=data,
            headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req) as response:
                result = json.loads(response.read().decode("utf-8"))
                usage = result.get("usage", {})
                p_cnt = usage.get("prompt_tokens", 0)
                e_cnt = usage.get("completion_tokens", 0)
                self.prompt_tokens_used += p_cnt
                self.eval_tokens_used += e_cnt
                if p_cnt > 0 or e_cnt > 0:
                    print(f"   📊 [토큰 사용량 (vLLM)] 입력(Prompt): {p_cnt:,}개 | 생성(Output): {e_cnt:,}개 | 합계: {p_cnt + e_cnt:,}개")
                choices = result.get("choices", [])
                if choices:
                    return choices[0].get("message", {}).get("content", "").strip()
                return ""
        except urllib.error.URLError as e:
            raise ConnectionError(
                f"\n[오류] vLLM 서버에 연결할 수 없습니다 ({self.url}).\n"
                f"터미널에서 먼저 다음 명령어로 vLLM을 켜주세요:\n"
                f"  vllm serve {self.model_name} --port 8000 --gpu-memory-utilization 0.85 --max-model-len 8192\n"
            ) from e

    def generate_with_logprobs(self, prompt: Any, top_logprobs: int = 5) -> dict:
        """vLLM /v1/chat/completions REST API를 호출하여 텍스트 및 토큰 logprobs 반환"""
        messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "logprobs": True,
            "top_logprobs": top_logprobs
        }
        if "qwen" in self.model_name.lower():
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.url,
            data=data,
            headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req) as response:
                result = json.loads(response.read().decode("utf-8"))
                usage = result.get("usage", {})
                p_cnt = usage.get("prompt_tokens", 0)
                e_cnt = usage.get("completion_tokens", 0)
                self.prompt_tokens_used += p_cnt
                self.eval_tokens_used += e_cnt
                if p_cnt > 0 or e_cnt > 0:
                    print(f"   📊 [토큰 사용량 (vLLM)] 입력(Prompt): {p_cnt:,}개 | 생성(Output): {e_cnt:,}개 | 합계: {p_cnt + e_cnt:,}개")
                choices = result.get("choices", [])
                if not choices:
                    return {"response": "", "logprobs": []}
                content = choices[0].get("message", {}).get("content", "").strip()
                logprobs_obj = choices[0].get("logprobs") or {}
                content_lps = logprobs_obj.get("content", [])
                return {
                    "response": content,
                    "logprobs": content_lps
                }
        except urllib.error.URLError as e:
            raise ConnectionError(
                f"\n[오류] vLLM 서버에 연결할 수 없습니다 ({self.url}).\n"
                f"터미널에서 먼저 다음 명령어로 vLLM을 켜주세요:\n"
                f"  vllm serve {self.model_name} --port 8000 --gpu-memory-utilization 0.85 --max-model-len 8192\n"
            ) from e


# ==========================================
# 2. 데이터셋 캐싱 및 로더
# ==========================================
_DATASET_CACHE: Dict[tuple[str, str], List[dict]] = {}

def load_dataset(dataset_name: str) -> List[dict]:
    """데이터셋 전체를 메모리에 캐싱하여 인덱스 접근 가속화"""
    key = dataset_name.lower()
    default_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    base_dir = os.path.abspath(os.path.expanduser(os.environ.get("MEDICAL_RAG_DATA_DIR", default_dir)))
    cache_key = (base_dir, key)
    if cache_key in _DATASET_CACHE:
        return _DATASET_CACHE[cache_key]

    items = []

    if key == "medqa":
        path = os.path.join(base_dir, "medqa_test.json")
        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                d = json.loads(line)
                items.append({
                    "id": f"medqa_{i}",
                    "question": d.get("question", ""),
                    "options": d.get("options", {}),
                    "ground_truth": d.get("answer_idx"),
                    "meta": {"raw": d}
                })

    elif key == "medmcqa":
        path = os.path.join(base_dir, "medmcqa_test.json")
        cop_map = {1: "A", 2: "B", 3: "C", 4: "D"}
        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                d = json.loads(line)
                options = {
                    "A": d.get("opa", ""),
                    "B": d.get("opb", ""),
                    "C": d.get("opc", ""),
                    "D": d.get("opd", "")
                }
                items.append({
                    "id": d.get("id", f"medmcqa_{i}"),
                    "question": d.get("question", ""),
                    "options": options,
                    "ground_truth": cop_map.get(d.get("cop")),
                    "meta": {"subject_name": d.get("subject_name"), "exp": d.get("exp"), "subset": d.get("subject_name")}
                })

    elif key == "pubmedqa":
        path = os.path.join(base_dir, "pubmedqa_test.json")
        with open(path, "r", encoding="utf-8") as f:
            data_dict = json.load(f)
            ans_map = {"yes": "A", "no": "B", "maybe": "C"}
            for pmid, d in data_dict.items():
                items.append({
                    "id": f"pubmedqa_{pmid}",
                    "question": d.get("QUESTION", ""),
                    "options": {"A": "yes", "B": "no", "C": "maybe"},
                    "ground_truth": ans_map.get(d.get("final_decision")),
                    "meta": {"pmid": pmid, "long_answer": d.get("LONG_ANSWER")}
                })
    elif key == "mmlu":
        path = os.path.join(base_dir, "mmlu_medical_test.json")
        with open(path, "r", encoding="utf-8") as f:
            data_list = json.load(f)
            for i, d in enumerate(data_list):
                items.append({
                    "id": d.get("id", f"mmlu_{i}"),
                    "question": d.get("question", ""),
                    "options": d.get("options", {}),
                    "ground_truth": d.get("answer"),
                    "meta": {"subset": d.get("subset"), "raw": d}
                })
    elif key in ("mmlu_pro", "mmlu_pro_health"):
        path = os.path.join(base_dir, "mmlu_pro_health_test.json")
        with open(path, "r", encoding="utf-8") as f:
            data_list = json.load(f)
            for i, d in enumerate(data_list):
                items.append({
                    "id": d.get("id", f"mmlu_pro_{i}"),
                    "question": d.get("question", ""),
                    "options": d.get("options", {}),
                    "ground_truth": d.get("answer"),
                    "meta": {"subset": d.get("category", "health"), "raw": d}
                })
    else:
        raise ValueError(f"지원하지 않는 데이터셋: {dataset_name} (medqa, medmcqa, pubmedqa, mmlu, mmlu_pro_health 중 선택)")

    _DATASET_CACHE[cache_key] = items
    return items


def get_query_by_index(dataset_name: str, index: int) -> MedicalQuery:
    """인덱스 번호에 해당하는 MedicalQuery 인스턴스 반환"""
    items = load_dataset(dataset_name)
    if index < 0 or index >= len(items):
        raise IndexError(f"인덱스 {index}가 유효 범위를 벗어났습니다 (총 {len(items)}건, 0 ~ {len(items)-1})")
    item = items[index]
    return MedicalQuery(
        id=item["id"],
        question=item["question"],
        options=item["options"],
        ground_truth=item["ground_truth"],
        meta=item.get("meta", {})
    )


def serialize_retrieved_docs(docs: List[Any], max_chars: int = 200) -> List[dict]:
    """검색된 문서 목록을 컴팩트한 JSON 직렬화 구조로 변환"""
    if not docs:
        return []
    res = []
    for d in docs:
        content = getattr(d, "content", "").strip()
        snippet = content[:max_chars].strip() + ("..." if len(content) > max_chars else "")
        res.append({
            "doc_id": getattr(d, "doc_id", ""),
            "source": getattr(d, "source", ""),
            "title": getattr(d, "title", ""),
            "score": round(float(getattr(d, "score", 0.0)), 3),
            "snippet": snippet
        })
    return res


# ==========================================
# 3. 단일 문제 추론 실행기
# ==========================================
def evaluate_single_query(
    query: MedicalQuery,
    generator: DualExpertGenerator,
    judge: ConsensusJudge,
    diagnoser: ConflictDiagnoser,
    synthesizer: UnifiedConsensusSynthesizer,
    args: argparse.Namespace,
    refiner: Optional[ContrastiveRefiner] = None,
    problem_idx: Optional[int] = None
) -> Dict[str, Any]:
    """단일 질문에 대해 Stage 1 ~ Stage 3 파이프라인 수행 및 결과 반환"""
    if problem_idx is None:
        try:
            problem_idx = int(str(query.id).split("_")[-1])
        except Exception:
            problem_idx = 0

    print(f"\n[1] 테스트 문제 접수 (ID: {query.id}, Index: {problem_idx})")
    print(f" • 질문: {query.question}")
    print(" • 보기 (Options):")
    for k, v in query.options.items():
        print(f"    ({k}) {v}")
    if query.ground_truth:
        print(f" • 실제 정답 (Ground Truth): ({query.ground_truth})")

    if hasattr(generator.llm_engine, "reset_token_counts"):
        generator.llm_engine.reset_token_counts()

    # [모드 1: E_CoT 단독 베이스라인 실행]
    if args.mode == "cot":
        print("\n" + "-"*50)
        print("🧠 [베이스라인: E_CoT (내부 지식 추론)] 실행 중...")
        r_cot = generator.generate_cot(query, compute_entropy=False)
        print(f" • CoT 최종 선택: ({r_cot.final_choice})")
        print(f" • CoT 진단 후보: {r_cot.diagnosis}")
        print(f" • CoT 추론 과정:\n{r_cot.reasoning_chain}")

        is_corr = (r_cot.final_choice.upper() == query.ground_truth.upper()) if query.ground_truth else None
        p_tot, e_tot = (0, 0)
        if hasattr(generator.llm_engine, "get_token_counts"):
            p_tot, e_tot = generator.llm_engine.get_token_counts()
            print(f"🎯 [문제 전체 실측 토큰 (E_CoT 단독)]: 입력 {p_tot:,}개 | 생성 {e_tot:,}개 | 총합 {p_tot + e_tot:,}개")

        return {
            "problem_idx": problem_idx,
            "query_id": query.id,
            "question": query.question,
            "options": query.options,
            "ground_truth": query.ground_truth,
            "subset": query.meta.get("subset", ""),
            "mode": "cot",
            "search_query": None,
            "cot_choice": r_cot.final_choice,
            "rag_choice": None,
            "final_choice": r_cot.final_choice,
            "final_diagnosis": r_cot.diagnosis,
            "reasoning": r_cot.reasoning_chain,
            "cot_reasoning": r_cot.reasoning_chain,
            "cot_diagnosis": r_cot.diagnosis,
            "cot_entropy": r_cot.entropy,
            "cot_q_int": r_cot.q_int,
            "retrieved_docs": [],
            "early_exit_triggered": False,
            "is_correct": is_corr,
            "cot_correct": is_corr,
            "rag_correct": None,
            "cot_score": 0.0,
            "rag_score": 0.0,
            "prompt_tokens": p_tot,
            "eval_tokens": e_tot,
            "total_tokens": p_tot + e_tot,
            "stage1": {
                "cot": {
                    "choice": r_cot.final_choice,
                    "correct": is_corr,
                    "diagnosis": r_cot.diagnosis,
                    "reasoning_process": r_cot.reasoning_chain,
                    "entropy": r_cot.entropy,
                    "q_int": r_cot.q_int
                },
                "rag": None,
                "retrieved_docs_stage1": []
            },
            "stage2": None,
            "stage3": None
        }

    # [모드 2: E_RAG 단독 베이스라인 실행]
    if args.mode == "rag":
        print("\n" + "-"*50)
        print("📚 [베이스라인: E_RAG (1차 검색 + 근거 추론)] 실행 중...")
        r_rag = generator.generate_rag(query, compute_entropy=False)
        if hasattr(r_rag, "search_queries") and r_rag.search_queries:
            print(" • 추출된 1차 BM25 검색 쿼리 (K=2):")
            for q_i, q_t in enumerate(r_rag.search_queries, 1):
                print(f"   [{q_i}] {q_t}")
        else:
            print(f" • 추출된 1차 BM25 검색 쿼리: {getattr(r_rag, 'search_query', query.question)}")
        print(f" • 주입된 1차 검색 최정예 문서 {len(r_rag.retrieved_docs)}건:")
        for i, doc in enumerate(r_rag.retrieved_docs, 1):
            print(f"   [{i}] [{doc.source.upper()}] {doc.title} (점수: {doc.score:.2f})")
        print(f"\n • RAG 최종 선택: ({r_rag.final_choice})")
        print(f" • RAG 진단 결론: {r_rag.diagnosis}")
        print(f" • RAG 문헌 분석:\n{r_rag.reasoning_chain}")

        is_corr = (r_rag.final_choice.upper() == query.ground_truth.upper()) if query.ground_truth else None
        p_tot, e_tot = (0, 0)
        if hasattr(generator.llm_engine, "get_token_counts"):
            p_tot, e_tot = generator.llm_engine.get_token_counts()
            print(f"🎯 [문제 전체 실측 토큰 (E_RAG 단독)]: 입력 {p_tot:,}개 | 생성 {e_tot:,}개 | 총합 {p_tot + e_tot:,}개")

        rag_docs = serialize_retrieved_docs(r_rag.retrieved_docs)
        return {
            "problem_idx": problem_idx,
            "query_id": query.id,
            "question": query.question,
            "options": query.options,
            "ground_truth": query.ground_truth,
            "subset": query.meta.get("subset", ""),
            "mode": "rag",
            "search_query": getattr(r_rag, "search_query", query.question),
            "cot_choice": None,
            "rag_choice": r_rag.final_choice,
            "final_choice": r_rag.final_choice,
            "final_diagnosis": r_rag.diagnosis,
            "reasoning": r_rag.reasoning_chain,
            "rag_reasoning": r_rag.reasoning_chain,
            "rag_diagnosis": r_rag.diagnosis,
            "rag_entropy": r_rag.entropy,
            "rag_q_int": r_rag.q_int,
            "retrieved_docs": rag_docs,
            "stage1_retrieved_docs": rag_docs,
            "early_exit_triggered": False,
            "is_correct": is_corr,
            "cot_correct": None,
            "rag_correct": is_corr,
            "cot_score": 0.0,
            "rag_score": 0.0,
            "prompt_tokens": p_tot,
            "eval_tokens": e_tot,
            "total_tokens": p_tot + e_tot,
            "stage1": {
                "cot": None,
                "rag": {
                    "choice": r_rag.final_choice,
                    "correct": is_corr,
                    "diagnosis": r_rag.diagnosis,
                    "evidence_analysis": r_rag.reasoning_chain,
                    "entropy": r_rag.entropy,
                    "q_int": r_rag.q_int
                },
                "retrieved_docs_stage1": rag_docs
            },
            "stage2": None,
            "stage3": None
        }

    # [모드 3: FULL 에이전틱 RAG 전체 파이프라인]
    # [Stage 1 - 트랙 1] E_CoT 실행
    print("\n" + "-"*50)
    print("🧠 [트랙 1: E_CoT (내부 지식 추론 + 섀넌 엔트로피)] 실행 중...")
    r_cot = generator.generate_cot(query)
    print(f" • CoT 최종 선택: ({r_cot.final_choice})")
    print(f" • CoT 진단 후보: {r_cot.diagnosis}")
    print(f" • 평균 섀넌 엔트로피 (H): {r_cot.entropy:.4f}")
    print(f" • MA-RAG Q_int 점수 (-H) : {r_cot.q_int:.4f}")
    print(f" • CoT 추론 과정:\n{r_cot.reasoning_chain}")

    # [Stage 1 - 트랙 2] E_RAG 실행
    print("\n" + "-"*50)
    print("📚 [트랙 2: E_RAG (1차 검색 + 근거 추론 + 섀넌 엔트로피)] 실행 중...")
    r_rag = generator.generate_rag(query)
    if hasattr(r_rag, "search_queries") and r_rag.search_queries:
        print(" • 추출된 1차 BM25 검색 쿼리 (K=2):")
        for q_i, q_t in enumerate(r_rag.search_queries, 1):
            print(f"   [{q_i}] {q_t}")
    else:
        print(f" • 추출된 1차 BM25 검색 쿼리: {getattr(r_rag, 'search_query', query.question)}")
    print(f" • 주입된 1차 검색 최정예 문서 {len(r_rag.retrieved_docs)}건:")
    for i, doc in enumerate(r_rag.retrieved_docs, 1):
        print(f"   [{i}] [{doc.source.upper()}] {doc.title} (점수: {doc.score:.2f})")
    print(f"\n • RAG 최종 선택: ({r_rag.final_choice})")
    print(f" • RAG 진단 결론: {r_rag.diagnosis}")
    print(f" • 평균 섀넌 엔트로피 (H): {r_rag.entropy:.4f}")
    print(f" • MA-RAG Q_int 점수 (-H) : {r_rag.q_int:.4f}")
    print(f" • RAG 문헌 분석:\n{r_rag.reasoning_chain}")

    # [Stage 1 종합 판정 및 Early Exit 게이팅]
    print("\n" + "="*70)
    print("📊 [Stage 1 종합 판정 및 엔트로피 산출 결과]")
    print(f" • E_CoT 선택 : ({r_cot.final_choice}) | H: {r_cot.entropy:.4f} (Q_int: {r_cot.q_int:.4f})")
    print(f" • E_RAG 선택 : ({r_rag.final_choice}) | H: {r_rag.entropy:.4f} (Q_int: {r_rag.q_int:.4f})")
    if query.ground_truth:
        print(f" • 실제 정답   : ({query.ground_truth})")
    print("="*70)

    is_same = (r_cot.final_choice.upper() == r_rag.final_choice.upper()) and bool(r_cot.final_choice)
    early_exit_approved = False
    s_cot = 0.0
    s_rag = 0.0

    if is_same and getattr(default_config, 'early_exit_enabled', False) and not args.force_stage2_3:
        print(f"\n🔍 [1차 확인: 선택지 일치] ({r_cot.final_choice}) == ({r_rag.final_choice})")
        print("\n" + "-"*50)
        print("⚖️  [CAMEC Early Exit Gate: Consensus Judge 3차원 점수 평가] 실행 중...")
        s1_out = Stage1Output(query=query, r_cot=r_cot, r_rag=r_rag)
        early_report = judge.run_early_exit(s1_out)

        s_cot = early_report.cot_score.total_score
        s_rag = early_report.rag_score.total_score
        tau = args.threshold

        print("\n" + "="*70)
        print("📋 [CAMEC LLM-as-a-Judge 3차원 평가 결과 (품질 점수 기반)]")
        print("="*70)
        print(f" • E_CoT 평가 점수 : 정확성(0.6)={early_report.cot_score.correctness:.1f} | 완결성(0.2)={early_report.cot_score.completeness:.1f} | 안전성(0.2)={early_report.cot_score.safety:.1f}")
        print(f"   └──▶ 가중 총점: {s_cot:.2f}점 / 10.0점")
        print(f" • E_RAG 평가 점수 : 정확성(0.6)={early_report.rag_score.correctness:.1f} | 완결성(0.2)={early_report.rag_score.completeness:.1f} | 안전성(0.2)={early_report.rag_score.safety:.1f}")
        print(f"   └──▶ 가중 총점: {s_rag:.2f}점 / 10.0점")

        cond_quality = (round(s_cot, 2) >= round(tau, 2)) or (round(s_rag, 2) >= round(tau, 2))
        early_exit_approved = cond_quality

        print("\n🚪 [Early Exit 게이트 조건 판정 (CAMEC 품질 점수 기준)]")
        print(f" • 기준 품질 임계치 (tau)         : {tau:.2f}점")
        print(f" • 선택지 일치 여부              : ✅ 일치 (CoT={r_cot.final_choice} == RAG={r_rag.final_choice})")
        print(f" • 품질 기준 충족 여부 (최고 점수): {'✅ 통과' if cond_quality else '❌ 미달'} (Max: {max(s_cot, s_rag):.2f} >= {tau:.2f})")

        if early_exit_approved and not args.force_stage2_3:
            print(f"\n🎉 [판정: Early Exit 최종 승인!] ──▶ Stage 2, 3 및 소견서 작성 생략 후 E_CoT 결정으로 즉시 조기 종료")
            print("="*70)
            print("🏁 [Early Exit 조기 종료 결과]")
            print("="*70)
            print(f" • 확정 선택지 : ({r_cot.final_choice})")
            print(f" • 확정 진단명 : {r_cot.diagnosis}")
            if query.ground_truth:
                status_str = "정답 (CORRECT) 🎉" if r_cot.final_choice.upper() == query.ground_truth.upper() else "오답 (INCORRECT) ⚠️"
                print(f" • 실제 정답 비교   : Ground Truth ({query.ground_truth}) ──▶ {status_str}")
            print("="*70)

            is_corr = (r_cot.final_choice.upper() == query.ground_truth.upper()) if query.ground_truth else None
            p_tot, e_tot = (0, 0)
            if hasattr(generator.llm_engine, "get_token_counts"):
                p_tot, e_tot = generator.llm_engine.get_token_counts()
                print(f"🎯 [문제 전체 실측 토큰 (Stage 1 Early Exit)]: 입력 {p_tot:,}개 | 생성 {e_tot:,}개 | 총합 {p_tot + e_tot:,}개")
            stage1_docs = serialize_retrieved_docs(r_rag.retrieved_docs)
            return {
                "problem_idx": problem_idx,
                "query_id": query.id,
                "question": query.question,
                "options": query.options,
                "ground_truth": query.ground_truth,
                "subset": query.meta.get("subset", ""),
                "mode": "full",

                # [최종 확정 결론]
                "final_choice": r_cot.final_choice,
                "final_diagnosis": r_cot.diagnosis,
                "reasoning": r_cot.reasoning_chain,
                "final_reasoning": r_cot.reasoning_chain,
                "is_correct": is_corr,

                # [Stage 1: 이원 전문가 전수 기록]
                "cot_choice": r_cot.final_choice,
                "rag_choice": r_rag.final_choice,
                "cot_correct": is_corr,
                "rag_correct": (r_rag.final_choice.upper() == query.ground_truth.upper()) if query.ground_truth else None,
                "cot_diagnosis": r_cot.diagnosis,
                "rag_diagnosis": r_rag.diagnosis,
                "cot_reasoning": r_cot.reasoning_chain,
                "rag_reasoning": r_rag.reasoning_chain,
                "cot_entropy": r_cot.entropy,
                "rag_entropy": r_rag.entropy,
                "cot_q_int": r_cot.q_int,
                "rag_q_int": r_rag.q_int,
                "cot_score": s_cot,
                "rag_score": s_rag,
                "stage1_retrieved_docs": stage1_docs,

                # [Stage 2: 조기 종료 판정]
                "early_exit_triggered": True,
                "has_conflict": False,
                "conflict_dimension": "",
                "conflict_summary": "선택지 일치 및 CAMEC 품질 점수 기준 충족으로 조기 종료 (Early Exit)",
                "queries_k2": [],
                "conflict_raw_output": "",

                # [Stage 3: D2-RAG ACD (Early Exit이므로 미실행)]
                "cd_mode": "early_exit",
                "delta_utility": None,
                "ppl_base": None,
                "ppl_ctx": None,
                "base_choice": None,
                "context_choice": None,
                "base_raw_output": "",
                "context_raw_output": "",
                "stage3_supplementary_docs": [],

                # [하위 호환 플랫 키]
                "retrieved_docs": stage1_docs,
                "search_query": getattr(r_rag, "search_query", query.question),
                "prompt_tokens": p_tot,
                "eval_tokens": e_tot,
                "total_tokens": p_tot + e_tot,

                # [계층형 구조화 딕셔너리]
                "stage1": {
                    "cot": {
                        "choice": r_cot.final_choice,
                        "correct": is_corr,
                        "diagnosis": r_cot.diagnosis,
                        "reasoning_process": r_cot.reasoning_chain,
                        "entropy": r_cot.entropy,
                        "q_int": r_cot.q_int,
                        "camec_score": s_cot
                    },
                    "rag": {
                        "choice": r_rag.final_choice,
                        "correct": (r_rag.final_choice.upper() == query.ground_truth.upper()) if query.ground_truth else None,
                        "diagnosis": r_rag.diagnosis,
                        "evidence_analysis": r_rag.reasoning_chain,
                        "entropy": r_rag.entropy,
                        "q_int": r_rag.q_int,
                        "camec_score": s_rag
                    },
                    "retrieved_docs_stage1": stage1_docs
                },
                "stage2": {
                    "early_exit_triggered": True,
                    "has_conflict": False,
                    "conflict_dimension": "",
                    "conflict_summary": "선택지 일치 및 높은 확신도로 조기 종료",
                    "conflict_queries": []
                },
                "stage3": None
            }

        if args.force_stage2_3 and early_exit_approved:
            print(f"\n⚡ [--force_stage2_3 옵션 활성화] Early Exit 조건이 충족되었으나 강제로 Stage 2, 3 전체 파이프라인을 계속 진행합니다.")
        else:
            reasons = [f"최고 품질 점수({max(s_cot, s_rag):.2f}점)가 임계치({tau:.2f}점) 미달"]
            print(f"\n⚡ [판정: Early Exit 기각 ──▶ Stage 2 갈등 진단 및 심층 검증으로 이동]")
            print(f" • 기각 사유: {', '.join(reasons)}")
    else:
        if is_same:
            print(f"\n🔍 [선택지 일치: ({r_cot.final_choice}) == ({r_rag.final_choice})]")
            print("두 응답에 대한 보충 검색을 진행합니다.")
        else:
            print(f"\n⚡ [판정: 선택지 불일치!] ({r_cot.final_choice}) != ({r_rag.final_choice}) ──▶ Stage 2 갈등 진단으로 직행")

    # [Stage 2] Conflict Diagnoser (MA-RAG K=2 쿼리 생성)
    print("\n" + "-"*50)
    print("🔍 [Stage 2: Conflict Diagnoser (MA-RAG K=2 쿼리 생성)] 실행 중...")
    s1_out = Stage1Output(query=query, r_cot=r_cot, r_rag=r_rag)
    s2_out = diagnoser.run(s1_out)

    print("\n" + "="*70)
    print("🎯 [Stage 2 갈등 쟁점 분석 및 BM25 K=2 보충 검색 쿼리 (MA-RAG)]")
    print("="*70)
    if s2_out.diagnosis.raw_output:
        print("📝 [LLM 원본 출력 (Raw Generation)]:")
        print(s2_out.diagnosis.raw_output.strip())
        print("\n" + "-"*50)
    print("🔍 [최종 정제된 보충 검색 쿼리 (K=2)]:")
    for idx, q_text in enumerate(s2_out.diagnosis.conflict_queries, 1):
        print(f"   [{idx}] {q_text}")
    print("="*70)

    # [Stage 3: D2-RAG Utility-Aware Contrastive Decoding]
    if refiner is not None:
        print("\n" + "-"*50)
        print("⚖️  [Stage 3: 문헌 유용성 추정 및 선택지 보정] 실행 중...")
        s3_out = refiner.run(s2_out)
        refined_rag = s3_out.r_rag_updated
        delta = s3_out.delta_utility
        strategy = s3_out.cd_mode
        supp_docs = s3_out.supplementary_docs

        print("\n" + "="*70)
        print(f"📚 [Stage 3 타겟 보충 검색 문헌 {len(supp_docs)}건 (D_new)]")
        print("="*70)
        for idx, doc in enumerate(supp_docs, 1):
            source_tag = f"[{doc.source.upper()}]" if hasattr(doc, "source") and doc.source else "[DOC]"
            pmid_str = f" (PMID: {doc.pmid})" if getattr(doc, "pmid", None) else ""
            print(f"   [{idx}] {source_tag} {doc.title}{pmid_str} (점수: {doc.score:.2f})")
            print(f"       발췌: {doc.content.strip()[:200]}...\n")

        print("="*70)
        print(f"⚖️  [Stage 3 선택지 보정 결과: 전략={strategy}, 문서 유용성 δ={delta:.4f}]")
        print(f" • Base 선택: ({s3_out.choice_base}) | Context 선택: ({s3_out.choice_ctx}) | RAG 갱신 선택: ({refined_rag.final_choice})")
        print("="*70)

        # [Stage 4: CoT vs D2 합의 판정 및 E_RAG(Diag) 임상 감별 진단 백지 판정]
        print("\n" + "-"*50)
        print("🏛️  [Stage 4: CoT vs D2 합의 판정 및 E_RAG(Diag) 백지 판정] 실행 중...")
        final_report = judge.synthesize(s3_out)

        raw_reps = getattr(final_report, "raw_reports", {}) or {}
        case_type = raw_reps.get("case", "")
        cot_c = raw_reps.get("cot_choice", "")
        d2_c = raw_reps.get("d2_choice", "")
        if "cot_d2_agreement" in case_type:
            print(f" • [CoT == D2 일치 합의군] 즉시 확정: ({final_report.final_choice}) (일치 후보: {cot_c})")
        else:
            print(f" • [CoT != D2 갈등군] CoT=({cot_c}) vs D2=({d2_c}) ──▶ E_RAG(Diag) 감별진단 백지 판결: ({final_report.final_choice})")
        print(f" • 최종 확정 선택지 : ({final_report.final_choice})")
        if query.ground_truth:
            status_str = "정답 (CORRECT) 🎉" if final_report.final_choice.upper() == query.ground_truth.upper() else "오답 (INCORRECT) ⚠️"
            print(f" • 실제 정답 비교   : Ground Truth ({query.ground_truth}) ──▶ {status_str}")
        print(f" • 최종 확정 진단명 : {final_report.final_diagnosis}")
        print(f" • 처치 권고 사항   : {final_report.clinical_recommendation}")
        print(f" • 종합 임상 소견   :\n{final_report.consensus_rationale}")
        print("="*70)

        is_corr = (final_report.final_choice.upper() == query.ground_truth.upper()) if query.ground_truth else None
        p_tot, e_tot = (0, 0)
        if hasattr(generator.llm_engine, "get_token_counts"):
            p_tot, e_tot = generator.llm_engine.get_token_counts()
            print(f"🎯 [문제 전체 실측 토큰 (Stage 1~4 완주)]: 입력 {p_tot:,}개 | 생성 {e_tot:,}개 | 총합 {p_tot + e_tot:,}개")
        stage1_docs = serialize_retrieved_docs(r_rag.retrieved_docs)
        stage3_docs = serialize_retrieved_docs(supp_docs)
        return {
            "problem_idx": problem_idx,
            "query_id": query.id,
            "question": query.question,
            "options": query.options,
            "ground_truth": query.ground_truth,
            "subset": query.meta.get("subset", ""),
            "mode": "full",

            # [최종 확정 결론]
            "final_choice": final_report.final_choice,
            "final_diagnosis": final_report.final_diagnosis,
            "reasoning": final_report.consensus_rationale,
            "final_reasoning": final_report.consensus_rationale,
            "clinical_recommendation": getattr(final_report, "clinical_recommendation", ""),
            "is_correct": is_corr,

            # [Stage 1: 이원 전문가 전수 기록]
            "cot_choice": r_cot.final_choice,
            "rag_choice": r_rag.final_choice,
            "cot_correct": (r_cot.final_choice.upper() == query.ground_truth.upper()) if query.ground_truth else None,
            "rag_correct": (r_rag.final_choice.upper() == query.ground_truth.upper()) if query.ground_truth else None,
            "cot_diagnosis": r_cot.diagnosis,
            "rag_diagnosis": r_rag.diagnosis,
            "cot_reasoning": r_cot.reasoning_chain,
            "rag_reasoning": r_rag.reasoning_chain,
            "cot_entropy": r_cot.entropy,
            "rag_entropy": r_rag.entropy,
            "cot_q_int": r_cot.q_int,
            "rag_q_int": r_rag.q_int,
            "cot_score": final_report.cot_score.total_score,
            "rag_score": final_report.rag_score.total_score,
            "stage1_retrieved_docs": stage1_docs,

            # [Stage 2: 갈등 진단 및 쿼리 생성 결과]
            "early_exit_triggered": False,
            "has_conflict": s2_out.diagnosis.has_conflict,
            "conflict_dimension": s2_out.diagnosis.conflict_dimension,
            "conflict_summary": s2_out.diagnosis.conflict_summary,
            "queries_k2": s2_out.diagnosis.conflict_queries,
            "conflict_raw_output": s2_out.diagnosis.raw_output,

            # [Stage 3: D2-RAG 대비 해독 전수 기록]
            "cd_mode": strategy,
            "delta_utility": delta,
            "ppl_base": getattr(s3_out, "ppl_base", 0.0),
            "ppl_ctx": getattr(s3_out, "ppl_ctx", 0.0),
            "base_choice": getattr(s3_out, "choice_base", ""),
            "context_choice": getattr(s3_out, "choice_ctx", ""),
            "base_raw_output": getattr(s3_out, "raw_base", ""),
            "context_raw_output": getattr(s3_out, "raw_ctx", ""),
            "stage3_supplementary_docs": stage3_docs,
            "d2_choice": refined_rag.final_choice,
            "context_correct": ((s3_out.choice_ctx or "").upper() == query.ground_truth.upper()) if query.ground_truth else None,
            "d2_correct": (refined_rag.final_choice.upper() == query.ground_truth.upper()) if query.ground_truth else None,

            # [Stage 4: 합의 가중치 및 최종 점수]
            "weights": final_report.weights,

            # [하위 호환 플랫 키]
            "retrieved_docs": serialize_retrieved_docs(r_rag.retrieved_docs + supp_docs),
            "search_query": getattr(r_rag, "search_query", query.question),
            "prompt_tokens": p_tot,
            "eval_tokens": e_tot,
            "total_tokens": p_tot + e_tot,

            # [계층형 구조화 딕셔너리]
            "stage1": {
                "cot": {
                    "choice": r_cot.final_choice,
                    "correct": (r_cot.final_choice.upper() == query.ground_truth.upper()) if query.ground_truth else None,
                    "diagnosis": r_cot.diagnosis,
                    "reasoning_process": r_cot.reasoning_chain,
                    "entropy": r_cot.entropy,
                    "q_int": r_cot.q_int,
                    "camec_score": s_cot
                },
                "rag": {
                    "choice": r_rag.final_choice,
                    "correct": (r_rag.final_choice.upper() == query.ground_truth.upper()) if query.ground_truth else None,
                    "diagnosis": r_rag.diagnosis,
                    "evidence_analysis": r_rag.reasoning_chain,
                    "entropy": r_rag.entropy,
                    "q_int": r_rag.q_int,
                    "camec_score": s_rag
                },
                "retrieved_docs_stage1": stage1_docs
            },
            "stage2": {
                "early_exit_triggered": False,
                "has_conflict": s2_out.diagnosis.has_conflict,
                "conflict_dimension": s2_out.diagnosis.conflict_dimension,
                "conflict_summary": s2_out.diagnosis.conflict_summary,
                "conflict_queries": s2_out.diagnosis.conflict_queries,
                "diagnoser_raw_output": s2_out.diagnosis.raw_output
            },
            "stage3": {
                "cd_mode": strategy,
                "delta_utility": delta,
                "ppl_base": getattr(s3_out, "ppl_base", 0.0),
                "ppl_ctx": getattr(s3_out, "ppl_ctx", 0.0),
                "base_choice": getattr(s3_out, "choice_base", ""),
                "context_choice": getattr(s3_out, "choice_ctx", ""),
                "base_raw_output": getattr(s3_out, "raw_base", ""),
                "context_raw_output": getattr(s3_out, "raw_ctx", ""),
                "supplementary_docs_stage3": stage3_docs,
                "d2_choice": refined_rag.final_choice,
            },
            "stage4": {
                "final_choice": final_report.final_choice,
                "cot_score": final_report.cot_score.total_score,
                "rag_score": final_report.rag_score.total_score,
                "weights": final_report.weights,
                "synthesized_report": final_report.consensus_rationale
            }
        }
    else:
        # [Fallback: Unified Consensus Synthesizer]
        print("\n" + "-"*50)
        print("⚖️  [Stage 3: Evidence-Rich Unified Consensus Synthesis] 실행 중...")
        final_report = synthesizer.run(s2_out)

        print("\n" + "="*70)
        print(f"📚 [Stage 3 타겟 보충 검색 문헌 {len(final_report.supplementary_docs)}건 (D_new)]")
        print("="*70)
        for idx, doc in enumerate(final_report.supplementary_docs, 1):
            pmid_str = f" (PMID: {doc.pmid})" if doc.pmid else ""
            print(f"   [{idx}] [{doc.source.upper()}] {doc.title}{pmid_str} (점수: {doc.score:.2f})")
            print(f"       발췌: {doc.content.strip()[:200]}...\n")

        print("="*70)
        print("🏥 [최종 확정 임상 소견서 (Unified Final Consensus Report)]")
        print("="*70)
        print(f" • 최종 확정 선택지 : ({final_report.final_choice})")
        if query.ground_truth:
            status_str = "정답 (CORRECT) 🎉" if final_report.final_choice.upper() == query.ground_truth.upper() else "오답 (INCORRECT) ⚠️"
            print(f" • 실제 정답 비교   : Ground Truth ({query.ground_truth}) ──▶ {status_str}")
        print(f" • 최종 확정 진단명 : {final_report.final_diagnosis}")
        print(f" • 처치 권고 사항   : {final_report.clinical_recommendation}")
        print(f" • 종합 임상 소견   :\n{final_report.consensus_rationale}")
        print("="*70)

        is_corr = (final_report.final_choice.upper() == query.ground_truth.upper()) if query.ground_truth else None
        p_tot, e_tot = (0, 0)
        if hasattr(generator.llm_engine, "get_token_counts"):
            p_tot, e_tot = generator.llm_engine.get_token_counts()
            print(f"🎯 [문제 전체 실측 토큰 (Stage 1~4 완주)]: 입력 {p_tot:,}개 | 생성 {e_tot:,}개 | 총합 {p_tot + e_tot:,}개")

        stage1_docs = serialize_retrieved_docs(r_rag.retrieved_docs)
        supp_docs = getattr(final_report, "supplementary_docs", [])
        stage3_docs = serialize_retrieved_docs(supp_docs)
        return {
            "problem_idx": problem_idx,
            "query_id": query.id,
            "question": query.question,
            "options": query.options,
            "ground_truth": query.ground_truth,
            "subset": query.meta.get("subset", ""),
            "mode": "full",

            # [최종 확정 결론]
            "final_choice": final_report.final_choice,
            "final_diagnosis": final_report.final_diagnosis,
            "reasoning": final_report.consensus_rationale,
            "final_reasoning": final_report.consensus_rationale,
            "clinical_recommendation": getattr(final_report, "clinical_recommendation", ""),
            "is_correct": is_corr,

            # [Stage 1: 이원 전문가 전수 기록]
            "cot_choice": r_cot.final_choice,
            "rag_choice": r_rag.final_choice,
            "cot_correct": (r_cot.final_choice.upper() == query.ground_truth.upper()) if query.ground_truth else None,
            "rag_correct": (r_rag.final_choice.upper() == query.ground_truth.upper()) if query.ground_truth else None,
            "cot_diagnosis": r_cot.diagnosis,
            "rag_diagnosis": r_rag.diagnosis,
            "cot_reasoning": r_cot.reasoning_chain,
            "rag_reasoning": r_rag.reasoning_chain,
            "cot_entropy": r_cot.entropy,
            "rag_entropy": r_rag.entropy,
            "cot_q_int": r_cot.q_int,
            "rag_q_int": r_rag.q_int,
            "cot_score": s_cot,
            "rag_score": s_rag,
            "stage1_retrieved_docs": stage1_docs,

            # [Stage 2: 갈등 진단 및 쿼리 생성 결과]
            "early_exit_triggered": False,
            "has_conflict": s2_out.diagnosis.has_conflict,
            "conflict_dimension": s2_out.diagnosis.conflict_dimension,
            "conflict_summary": s2_out.diagnosis.conflict_summary,
            "queries_k2": s2_out.diagnosis.conflict_queries,
            "conflict_raw_output": s2_out.diagnosis.raw_output,

            # [Stage 3: Fallback Synthesizer]
            "cd_mode": "unified_consensus",
            "delta_utility": None,
            "ppl_base": None,
            "ppl_ctx": None,
            "base_choice": None,
            "context_choice": None,
            "base_raw_output": "",
            "context_raw_output": "",
            "stage3_supplementary_docs": stage3_docs,

            # [하위 호환 플랫 키]
            "retrieved_docs": serialize_retrieved_docs(r_rag.retrieved_docs + supp_docs),
            "search_query": getattr(r_rag, "search_query", query.question),
            "prompt_tokens": p_tot,
            "eval_tokens": e_tot,
            "total_tokens": p_tot + e_tot,

            # [계층형 구조화 딕셔너리]
            "stage1": {
                "cot": {
                    "choice": r_cot.final_choice,
                    "correct": (r_cot.final_choice.upper() == query.ground_truth.upper()) if query.ground_truth else None,
                    "diagnosis": r_cot.diagnosis,
                    "reasoning_process": r_cot.reasoning_chain,
                    "entropy": r_cot.entropy,
                    "q_int": r_cot.q_int,
                    "camec_score": s_cot
                },
                "rag": {
                    "choice": r_rag.final_choice,
                    "correct": (r_rag.final_choice.upper() == query.ground_truth.upper()) if query.ground_truth else None,
                    "diagnosis": r_rag.diagnosis,
                    "evidence_analysis": r_rag.reasoning_chain,
                    "entropy": r_rag.entropy,
                    "q_int": r_rag.q_int,
                    "camec_score": s_rag
                },
                "retrieved_docs_stage1": stage1_docs
            },
            "stage2": {
                "early_exit_triggered": False,
                "has_conflict": s2_out.diagnosis.has_conflict,
                "conflict_dimension": s2_out.diagnosis.conflict_dimension,
                "conflict_summary": s2_out.diagnosis.conflict_summary,
                "conflict_queries": s2_out.diagnosis.conflict_queries,
                "diagnoser_raw_output": s2_out.diagnosis.raw_output
            },
            "stage3": {
                "cd_mode": "unified_consensus",
                "consensus_choice": final_report.final_choice,
                "clinical_recommendation": getattr(final_report, "clinical_recommendation", ""),
                "supplementary_docs_stage3": stage3_docs
            }
        }


# ==========================================
# 4. 메인 검증 및 배치 평가 실행부
# ==========================================
def build_argument_parser():
    parser = argparse.ArgumentParser(description="단일 Qwen3-8B 의료 에이전틱 RAG 평가")
    parser.add_argument("--data", type=str, default="medqa", choices=["medqa", "medmcqa", "pubmedqa", "mmlu", "mmlu_pro_health", "mmlu_pro"],
                        help="평가할 데이터셋 이름 (기본값: medqa)")
    parser.add_argument("--index", type=int, default=None,
                        help="단일 테스트할 문제 인덱스 번호 (지정 시 1문제 단건 실행)")
    parser.add_argument("--start_index", type=int, default=0,
                        help="배치 시작 인덱스 번호 (기본값: 0)")
    parser.add_argument("--end_index", type=int, default=None,
                        help="배치 종료 인덱스 번호 (포함하지 않음)")
    parser.add_argument("--num_samples", type=int, default=None,
                        help="풀이할 문제 개수 (예: --num_samples 10)")
    parser.add_argument("--all", action="store_true",
                        help="데이터셋 전체 문제를 순차적으로 풀이")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="LLM 디코딩 온도 (기본값: 0.0)")
    parser.add_argument("--k_per_corpus", type=int, default=32,
                        help="서브 코퍼스당 BM25 추출 문서 수 (기본값: 32)")
    parser.add_argument("--top_k", type=int, default=4,
                        help="MedCPT 리랭킹 후 최종 문서 수 (기본값: 4)")
    parser.add_argument("--threshold", type=float, default=8.5,
                        help="Early Exit 품질 점수 임계치 (기본값: 8.5)")
    parser.add_argument("--force_stage2_3", action="store_true",
                        help="Early Exit 조건을 만족하더라도 Stage 2, 3까지 강제 완주")
    parser.add_argument("--workers", type=int, default=1,
                        help="동시에 처리할 문항 수 (기본값: 1, 논문 실험: 32)")
    parser.add_argument("--mode", type=str, default="full", choices=["full", "cot", "rag"],
                        help="실행 모드: full (에이전틱 RAG 전체), cot (E_CoT 단독 베이스라인), rag (E_RAG 단독 베이스라인)")
    parser.add_argument("--engine", type=str, default="vllm", choices=["vllm"],
                        help="논문에 사용한 vLLM 서빙 엔진")
    parser.add_argument("--vllm_host", type=str, default="http://localhost:8000",
                        help="vLLM 호스트 주소 (기본값: http://localhost:8000)")
    parser.add_argument("--vllm_model", type=str,
                        default="Qwen/Qwen3-8B",
                        help="vLLM 서빙 모델 경로 또는 모델명 (기본값: Qwen/Qwen3-8B)")
    parser.add_argument("--output", type=str, default=None,
                        help="결과 JSONL 파일 저장 경로 (기본값: result/system1_{data}_{mode}.jsonl)")
    parser.add_argument("--log", type=str, default=None,
                        help="로그 파일 경로 (기본값: result/system1_{data}_{mode}.txt)")
    parser.add_argument("--indices_file", type=str, default=None,
                        help="실행할 문제 인덱스 목록이 담긴 JSON 파일 경로 (선택적 구제 실행용)")
    parser.add_argument("--d2_mode", choices=["legacy"], default="legacy",
                        help="학위논문 실험에 사용한 객관식 선택지 보정 방식")
    return parser


def main():
    parser = build_argument_parser()
    args = parser.parse_args()

    if args.workers <= 0:
        parser.error("--workers는 양수여야 합니다.")

    # 1. DualLogger 활성화 (지정된 로그 파일 또는 cmd_log.txt에 실시간 누적 저장)
    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "result")
    cmd_log_path = args.log or os.path.join(log_dir, f"system1_{args.data}_{args.mode}.txt")
    results_jsonl_path = args.output or os.path.join(log_dir, f"system1_{args.data}_{args.mode}.jsonl")
    results_jsonl_path = os.path.abspath(os.path.expanduser(results_jsonl_path))
    cmd_log_path = os.path.abspath(os.path.expanduser(cmd_log_path))

    if os.path.realpath(results_jsonl_path) == os.path.realpath(cmd_log_path) or (
        os.path.isfile(results_jsonl_path) and os.path.isfile(cmd_log_path)
        and os.path.samefile(results_jsonl_path, cmd_log_path)
    ):
        parser.error("--output과 --log에는 서로 다른 파일 경로를 지정하세요.")
    os.makedirs(os.path.dirname(results_jsonl_path), exist_ok=True)
    os.makedirs(os.path.dirname(cmd_log_path), exist_ok=True)
    dual_logger = DualLogger(cmd_log_path)
    sys.stdout = dual_logger
    sys.stderr = dual_logger

    # 2. 실행 대상 인덱스 목록 산출
    dataset_items = load_dataset(args.data)
    total_avail = len(dataset_items)

    if args.indices_file:
        with open(args.indices_file, "r", encoding="utf-8") as f:
            target_indices = json.load(f)
        print(f"실행 인덱스 파일: {args.indices_file}")
    elif args.index is not None:
        target_indices = [args.index]
    elif args.all:
        target_indices = list(range(total_avail))
    elif args.num_samples is not None:
        start = max(args.start_index, 0)
        end = min(start + args.num_samples, total_avail)
        target_indices = list(range(start, end))
    elif args.end_index is not None:
        start = max(args.start_index, 0)
        end = min(args.end_index, total_avail)
        target_indices = list(range(start, end))
    else:
        # 아무 옵션도 지정하지 않았을 때의 기본값: 0번 문제 단건 실행
        target_indices = [0]

    if not isinstance(target_indices, list) or not target_indices:
        parser.error("실행할 문항이 없습니다. 데이터 및 인덱스 범위를 확인하세요.")
    total_tasks = len(target_indices)
    if any(type(idx) is not int or not 0 <= idx < total_avail for idx in target_indices):
        parser.error("인덱스는 데이터셋 범위 안의 정수여야 합니다.")
    if len(set(target_indices)) != total_tasks:
        parser.error("실행할 문항 인덱스가 중복됩니다.")

    session_start_time = datetime.now()
    active_model_desc = f"vLLM ({args.vllm_model} @ {args.vllm_host})"

    print("\n" + "="*70)
    print(f"🚀 [실행 세션 시작: {session_start_time.strftime('%Y-%m-%d %H:%M:%S')}]")
    print("🔬 단일 Qwen3-8B 의료 에이전틱 RAG 평가")
    mode_desc = (
        "전체 에이전틱 RAG 파이프라인" if args.mode == "full" else
        "E_CoT 단독 베이스라인 (검색 없는 순수 내부 추론)" if args.mode == "cot" else
        "E_RAG 단독 베이스라인 (1차 BM25+MedCPT 검색 추론)"
    )
    print(f" • 실행 모드     : [{args.mode.upper()}] {mode_desc}")
    print(f" • 서빙 엔진     : [{args.engine.upper()}] {active_model_desc}")
    print(f" • 데이터셋     : {args.data.upper()} (전체 보유: {total_avail}건, 실행 계획: {total_tasks}건)")
    print(f" • 실행 인덱스   : {target_indices[0]} ~ {target_indices[-1]} (총 {total_tasks}건)")
    print(f" • 디코딩 설정   : Temperature {args.temperature}")
    if args.mode == "full":
        print(f" • D2 구현       : {args.d2_mode}")
    if args.mode != "cot":
        print(f" • 검색 설정     : 코퍼스당 {args.k_per_corpus}개 추출 ──▶ MedCPT Top-{args.top_k} 리랭킹")
    if args.mode == "full" and default_config.early_exit_enabled:
        print(f" • 조기종료 기준 : CAMEC Judge 총점 >= {args.threshold:.2f}점")
    print(f" • 로그 기록 경로 : {cmd_log_path}")
    print(f" • 결과 기록 경로 : {results_jsonl_path}")
    print(f" • 병렬 워커     : {args.workers} Threads")
    print("="*70)

    # 4. 누적 통계 트래커
    done_count = 0
    cot_correct = 0
    rag_correct = 0
    final_correct = 0
    early_exit_count = 0
    subset_stats: Dict[str, Dict[str, int]] = {}

    lock = threading.Lock()
    requested_indices = set(target_indices)

    # 이어하기(Resume) 지원 로직
    completed_indices = set()
    if os.path.exists(results_jsonl_path):
        with open(results_jsonl_path, "r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError(f"{results_jsonl_path}:{line_number}: 결과 레코드를 읽을 수 없습니다.")
                index = record.get("problem_idx")
                if type(index) is not int or not 0 <= index < total_avail:
                    raise ValueError(f"{results_jsonl_path}:{line_number}: 유효하지 않은 문항 인덱스입니다.")
                if (
                    record.get("d2_mode", "legacy") != args.d2_mode
                    or record.get("mode", args.mode) != args.mode
                    or record.get("query_id") != dataset_items[index]["id"]
                ):
                    raise ValueError(f"{results_jsonl_path}:{line_number}: 다른 조건 또는 데이터의 결과입니다.")
                if index not in requested_indices:
                    continue
                if index in completed_indices:
                    raise ValueError(f"{results_jsonl_path}:{line_number}: 중복 문항 인덱스 {index}")
                completed_indices.add(index)
                done_count += 1
                cot_correct += record.get("cot_correct") is True
                rag_correct += record.get("rag_correct") is True
                final_correct += record.get("is_correct") is True
                if record.get("early_exit_triggered") is True:
                    early_exit_count += 1
                sub = record.get("subset")
                if sub:
                    counts = subset_stats.setdefault(sub, {"total": 0, "final_correct": 0, "cot_correct": 0, "rag_correct": 0})
                    counts["total"] += 1
                    counts["final_correct"] += record.get("is_correct") is True
                    counts["cot_correct"] += record.get("cot_correct") is True
                    counts["rag_correct"] += record.get("rag_correct") is True
        if completed_indices:
            print(f"\n🔄 [이어하기 활성화] 기존 결과 파일({os.path.basename(results_jsonl_path)})에서 {len(completed_indices)}건 완료 확인.")
            print(f"   기존 누적 현황: E_CoT: {cot_correct}/{done_count} | E_RAG: {rag_correct}/{done_count} | 최종합의: {final_correct}/{done_count}")

    target_indices = [idx for idx in target_indices if idx not in completed_indices]
    print(f"📊 평가 대기 문제: {len(target_indices)}건 / 전체 대상 {total_tasks}건\n")
    if not target_indices:
        print("🎉 모든 문제가 이미 완료되었습니다!")
        return

    # 3. 검색 엔진 및 LLM 모듈 초기화
    default_config.bm25_candidate_k_per_corpus = args.k_per_corpus
    default_config.rerank_top_k = args.top_k
    default_config.early_exit_score_threshold = args.threshold

    llm = SimpleVLLMEngine(
        model_name=args.vllm_model,
        host=args.vllm_host,
        temperature=args.temperature,
        max_tokens=2048,
    )

    if args.mode == "cot":
        print(f"\n[초기화] E_CoT 모드: 검색기(BM25/MedCPT) 생략, {args.engine.upper()} 엔진 즉시 준비 완료!")
        retriever = None
        generator = DualExpertGenerator(config=default_config, retriever=None, llm_engine=llm)
        judge = None
        diagnoser = None
        synthesizer = None
        refiner = None
    elif args.mode == "rag":
        print(f"\n[초기화] E_RAG 모드: MedRAG 검색기 및 {args.engine.upper()} 엔진 로딩 중...")
        retriever = MedRAGRetriever(config=default_config, lazy_load_reranker=False)
        generator = DualExpertGenerator(config=default_config, retriever=retriever, llm_engine=llm)
        judge = None
        diagnoser = None
        synthesizer = None
        refiner = None
    else:
        print(f"\n[초기화] FULL 모드: 전체 에이전틱 RAG 모듈 ({args.engine.upper()}) 로딩 중...")
        retriever = MedRAGRetriever(config=default_config, lazy_load_reranker=False)
        generator = DualExpertGenerator(config=default_config, retriever=retriever, llm_engine=llm)
        judge = ConsensusJudge(config=default_config, llm_engine=llm)
        diagnoser = ConflictDiagnoser(config=default_config, llm_engine=llm)
        synthesizer = UnifiedConsensusSynthesizer(config=default_config, retriever=retriever, llm_engine=llm)
        refiner = ContrastiveRefiner(config=default_config, retriever=retriever, llm_engine=llm)

    def process_task(task_idx: int, problem_idx: int):
        if args.workers > 1:
            dual_logger.start_buffering()

        print("\n\n" + "#"*70)
        print(f"📌 [문제 처리 인덱스: {problem_idx} (진행 번호: {task_idx}/{total_tasks})]")
        print("#"*70)

        query = get_query_by_index(args.data, problem_idx)
        try:
            res = evaluate_single_query(
                query=query,
                generator=generator,
                judge=judge,
                diagnoser=diagnoser,
                synthesizer=synthesizer,
                args=args,
                refiner=refiner,
                problem_idx=problem_idx
            )
        except Exception as e:
            print(f"\n❌ [문제 {problem_idx} 실행 중 오류 발생]: {str(e)}")
            import traceback
            traceback.print_exc()
            if total_tasks == 1:
                raise
            res = {
                "problem_idx": problem_idx,
                "query_id": query.id,
                "question": query.question,
                "ground_truth": query.ground_truth,
                "subset": query.meta.get("subset", ""),
                "cot_choice": "ERROR",
                "rag_choice": "ERROR",
                "final_choice": "ERROR",
                "final_diagnosis": "ERROR",
                "early_exit_triggered": False,
                "is_correct": False,
                "cot_correct": False,
                "rag_correct": False,
                "error": str(e)
            }
        res["mode"] = args.mode
        res["d2_mode"] = args.d2_mode
        task_log = ""
        if args.workers > 1:
            task_log = dual_logger.stop_buffering()

        return task_idx, problem_idx, query, res, task_log

    def record_result(task_idx: int, problem_idx: int, query: MedicalQuery, res: dict, task_log: str = ""):
        nonlocal done_count, cot_correct, rag_correct, final_correct, early_exit_count
        with lock:
            done_count += 1
            progress_pct = (done_count / total_tasks) * 100.0

            if res.get("cot_correct") is True:
                cot_correct += 1
            if res.get("rag_correct") is True:
                rag_correct += 1
            if res.get("is_correct") is True:
                final_correct += 1
            if res.get("early_exit_triggered") is True:
                early_exit_count += 1

            sub = res.get("subset")
            if sub:
                if sub not in subset_stats:
                    subset_stats[sub] = {"total": 0, "final_correct": 0, "cot_correct": 0, "rag_correct": 0}
                subset_stats[sub]["total"] += 1
                if res.get("is_correct") is True:
                    subset_stats[sub]["final_correct"] += 1
                if res.get("cot_correct") is True:
                    subset_stats[sub]["cot_correct"] += 1
                if res.get("rag_correct") is True:
                    subset_stats[sub]["rag_correct"] += 1

            # JSONL 파일에 즉시 1줄씩 추가 저장 (동시성 락으로 안전하게 보호)
            with open(results_jsonl_path, "a", encoding="utf-8") as rf:
                rf.write(json.dumps(res, ensure_ascii=False) + "\n")
                rf.flush()

            # 한 문제 풀 때마다 실시간 누적 통계 출력 블록 구성
            stat_lines = [
                "\n" + "="*70,
                f"📊 [실시간 배치 누적 통계: {done_count}/{total_tasks} 완료 ({progress_pct:.1f}%)] 데이터셋 인덱스: {problem_idx}"
            ]
            if query.ground_truth:
                st = "✅ 정답 (CORRECT)" if res.get("is_correct") else "❌ 오답 (INCORRECT)"
                stat_lines.append(f" • 정답 여부 : GT ({query.ground_truth}) vs 예측 ({res.get('final_choice')}) ──▶ {st}")
                if res.get("subset"):
                    sub = res["subset"]
                    sub_info = subset_stats.get(sub, {})
                    s_tot = sub_info.get("total", 0)
                    s_corr = sub_info.get("final_correct", 0)
                    stat_lines.append(f" • 서브셋 (Subset)       : {sub} (해당 서브셋 누적 {s_corr}/{s_tot}, {s_corr/s_tot*100:.1f}%)")
                if args.mode == "cot":
                    stat_lines.append(f" • E_CoT 단독 누적 정확도    : {cot_correct/done_count*100:.2f}% ({cot_correct} / {done_count})")
                elif args.mode == "rag":
                    stat_lines.append(f" • E_RAG 단독 누적 정확도    : {rag_correct/done_count*100:.2f}% ({rag_correct} / {done_count})")
                else:
                    stat_lines.append(f" • E_CoT 단독 누적 정확도    : {cot_correct/done_count*100:.2f}% ({cot_correct} / {done_count})")
                    stat_lines.append(f" • E_RAG 단독 누적 정확도    : {rag_correct/done_count*100:.2f}% ({rag_correct} / {done_count})")
                    stat_lines.append(f" • 최종 합의 누적 정확도     : {final_correct/done_count*100:.2f}% ({final_correct} / {done_count})")
            if args.mode == "full":
                stat_lines.append(f" • Early Exit 누적 발동 비율 : {early_exit_count}/{done_count} ({early_exit_count/done_count*100:.1f}%)")
            stat_lines.append(f" • cmd_log 및 {os.path.basename(results_jsonl_path)} 에 실시간 추가 저장 완료")
            stat_lines.append("="*70)
            stat_block = "\n".join(stat_lines)

            if args.workers > 1:
                # 병렬 워커: 문제 풀이 전체 로그와 실시간 배치 누적 통계를 통째로 한 번에 원자적(Atomic) 출력!
                combined = task_log.rstrip() + "\n" + stat_block + "\n"
                dual_logger.write_atomic(combined)
            else:
                # 단일 워커: 이미 중간 과정이 실시간 출력되었으므로 통계 블록만 출력
                print(stat_block)

    # 5. 문제 풀이 루프 (순차 or 병렬)
    if args.workers <= 1:
        for task_idx, problem_idx in enumerate(target_indices, 1):
            _, _, query, res, task_log = process_task(task_idx, problem_idx)
            record_result(task_idx, problem_idx, query, res, task_log)
    else:
        print(f"\n⚡ [병렬 실행 모드 활성화] {args.workers}개의 워커 스레드로 동시 처리 시작...\n")
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            future_to_task = {
                executor.submit(process_task, task_idx, problem_idx): (task_idx, problem_idx)
                for task_idx, problem_idx in enumerate(target_indices, 1)
            }
            for future in as_completed(future_to_task):
                task_idx, problem_idx, query, res, task_log = future.result()
                record_result(task_idx, problem_idx, query, res, task_log)

    # 6. 전체 평가 완료 요약 리포트
    session_end_time = datetime.now()
    elapsed = session_end_time - session_start_time
    total_sec = int(elapsed.total_seconds())
    hours, rem = divmod(total_sec, 3600)
    mins, secs = divmod(rem, 60)
    elapsed_str = f"{hours}시간 {mins}분 {secs}초" if hours > 0 else f"{mins}분 {secs}초"

    print("\n\n" + "="*70)
    print(f"🏁 [실행 세션 종료: {session_end_time.strftime('%Y-%m-%d %H:%M:%S')} (총 소요 시간: {elapsed_str})]")
    print("🏆 [전체 평가 완료: 최종 종합 벤치마크 리포트]")
    print("="*70)
    print(f" • 모드              : [{args.mode.upper()}] {mode_desc}")
    print(f" • 데이터셋          : {args.data.upper()} (총 {done_count}건 완주)")
    print(f" • 서빙 엔진        : [{args.engine.upper()}] {active_model_desc}")
    if done_count > 0:
        if args.mode == "cot":
            print(f" • 🎯 E_CoT 베이스라인 정확도 : {cot_correct/done_count*100:.2f}% ({cot_correct} / {done_count})")
        elif args.mode == "rag":
            print(f" • 🎯 E_RAG 베이스라인 정확도 : {rag_correct/done_count*100:.2f}% ({rag_correct} / {done_count})")
        else:
            print(f" • E_CoT 단독 정확도 : {cot_correct/done_count*100:.2f}% ({cot_correct} / {done_count})")
            print(f" • E_RAG 단독 정확도 : {rag_correct/done_count*100:.2f}% ({rag_correct} / {done_count})")
            print(f" • Early Exit 발동률 : {early_exit_count}/{done_count} ({early_exit_count/done_count*100:.2f}%)")
            print(f" • 🎯 최종 파이프라인 정확도 : {final_correct/done_count*100:.2f}% ({final_correct} / {done_count})")
        if args.data == "mmlu" and subset_stats:
            print("\n" + "-"*70)
            print("📑 [MMLU Medical 서브셋별 세부 성적]")
            print(f" {'서브셋명 (Subset)':<26} {'문항수':<8} {'E_CoT 정확도':<16} {'최종 파이프라인 정확도':<18}")
            print("-" * 70)
            for sub, s_info in sorted(subset_stats.items()):
                tot = s_info["total"]
                if tot > 0:
                    fc = s_info["final_correct"]
                    cc = s_info["cot_correct"]
                    print(f" • {sub:<24} : {tot:<6} {cc}/{tot} ({cc/tot*100:5.2f}%)     {fc}/{tot} ({fc/tot*100:5.2f}%)")
            print("-" * 70)
    print(f" • 터미널 전체 로그 파일 : {cmd_log_path}")
    print(f" • 문제별 상세 결과 JSON : {results_jsonl_path}")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
