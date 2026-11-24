import os
from pathlib import Path
import json
import threading

# PyTorch CUDA 메모리 파편화 방지 설정
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from typing import List, Optional
from config import RAGConfig, default_config
from schema import RetrievedDocument

class MedRAGRetriever:

    def __init__(self, config: Optional[RAGConfig] = None, lazy_load_reranker: bool = True):
        self.config = config or default_config
        self.textbooks_searcher = None
        self.pubmed_searcher = None
        self.statpearls_searcher = None
        self.wikipedia_searcher = None
        self.reranker_model = None
        self.reranker_tokenizer = None
        self.device = self.config.device
        self._rerank_lock = threading.Lock()
        
        # 1. Pyserini LuceneSearcher 초기화
        self._init_searchers()
        
        # 2. MedCPT Cross-Encoder 초기화 (lazy loading 가능)
        if not lazy_load_reranker:
            self._init_reranker()

    def _init_searchers(self):
        """평가에 사용한 세 Lucene 인덱스를 열어 검색할 수 있는지 확인한다."""
        locations = {
            "textbooks": self.config.textbooks_index_path,
            "statpearls": self.config.statpearls_index_path,
            "pubmed": self.config.pubmed_index_path,
        }
        missing = [f"{name.upper()}_INDEX_PATH={path}" for name, path in locations.items()
                   if not Path(path).is_dir() or not any(Path(path).glob("segments_*"))]
        if missing:
            raise FileNotFoundError("Lucene 인덱스를 확인하세요 (docs/SETUP.md): " + ", ".join(missing))

        # Pyserini imports its optional OpenAI encoder even for local BM25.
        os.environ.setdefault("OPENAI_API_KEY", "unused-local-bm25")
        from pyserini.search.lucene import LuceneSearcher

        self.textbooks_searcher = LuceneSearcher(locations["textbooks"])
        self.statpearls_searcher = LuceneSearcher(locations["statpearls"])
        self.pubmed_searcher = LuceneSearcher(locations["pubmed"])

    def _init_reranker(self):
        """MedCPT Cross-Encoder 모델 로드 (스레드 안전)"""
        if self.reranker_model is not None:
            return

        with self._rerank_lock:
            if self.reranker_model is not None:
                return
            try:
                import torch
                from transformers import AutoTokenizer, AutoModelForSequenceClassification
                model_name = self.config.reranker_model_name
                self.reranker_tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.reranker_model = AutoModelForSequenceClassification.from_pretrained(model_name)
                
                if torch.cuda.is_available() and self.device == "cuda":
                    self.reranker_model = self.reranker_model.to("cuda")
                self.reranker_model.eval()
            except Exception as e:
                print(f"[Warning] MedCPT Reranker 로드 실패 (BM25 단독 점수로 폴백): {e}")
                self.reranker_model = None

    def search_bm25(self, query: str, k_per_corpus: Optional[int] = None, corpus: Optional[str] = None) -> List[RetrievedDocument]:
        """순수 3대 의학 코퍼스(textbooks, statpearls, pubmed)에서 독립적으로 BM25 후보군 추출 (Wikipedia 영구 배제)"""
        candidates: List[RetrievedDocument] = []
        k_per_corpus = k_per_corpus or self.config.bm25_candidate_k_per_corpus
        
        corpus_lower = (corpus or getattr(self.config, "use_corpus", "medical") or "medical").lower()
        if corpus_lower in ("all", "medical"):
            active_corpora = {"textbooks", "statpearls", "pubmed"}
        elif corpus_lower == "both":
            active_corpora = {"textbooks", "pubmed"}
        else:
            active_corpora = {c.strip() for c in corpus_lower.split(",") if c.strip()}
        
        # 위키피디아는 어떤 경우에도 100% 영구 배제
        active_corpora.discard("wikipedia")
        
        # 1. Textbooks 인덱스에서 독립적으로 k_per_corpus개 추출
        if "textbooks" in active_corpora and self.textbooks_searcher is not None:
            hits_tb = self.textbooks_searcher.search(query, k=k_per_corpus)
            for hit in hits_tb:
                doc = self.textbooks_searcher.doc(hit.docid)
                data = json.loads(doc.raw()) if doc else {}
                candidates.append(
                    RetrievedDocument(
                        doc_id=hit.docid,
                        source="textbooks",
                        title=data.get("title", "Medical Textbook"),
                        content=data.get("content", ""),
                        score=float(hit.score)
                    )
                )

        # 2. StatPearls 인덱스에서 독립적으로 k_per_corpus개 추출
        if "statpearls" in active_corpora and self.statpearls_searcher is not None:
            hits_sp = self.statpearls_searcher.search(query, k=k_per_corpus)
            for hit in hits_sp:
                doc = self.statpearls_searcher.doc(hit.docid)
                data = json.loads(doc.raw()) if doc else {}
                candidates.append(
                    RetrievedDocument(
                        doc_id=hit.docid,
                        source="statpearls",
                        title=data.get("title", "StatPearls Clinical Guideline"),
                        content=data.get("content", ""),
                        score=float(hit.score)
                    )
                )

        # 3. PubMed 인덱스에서 독립적으로 k_per_corpus개 추출
        if "pubmed" in active_corpora and self.pubmed_searcher is not None:
            hits_pm = self.pubmed_searcher.search(query, k=k_per_corpus)
            for hit in hits_pm:
                doc = self.pubmed_searcher.doc(hit.docid)
                data = json.loads(doc.raw()) if doc else {}
                candidates.append(
                    RetrievedDocument(
                        doc_id=hit.docid,
                        source="pubmed",
                        title=data.get("title", "Biomedical Article"),
                        content=data.get("content", ""),
                        score=float(hit.score),
                        pmid=data.get("PMID")
                    )
                )

        return candidates

    def rerank(self, query: str, candidates: List[RetrievedDocument], top_k: Optional[int] = None) -> List[RetrievedDocument]:
        """MedCPT Cross-Encoder로 정밀 채점하여 Top-K 선별 (기본 4개, 스레드 동시성 제어 및 메모리 최적화)"""
        top_k = top_k or self.config.rerank_top_k
        if not candidates:
            return []

        # Reranker 모델이 초기화되지 않았다면 지연 로딩 시도
        if self.reranker_model is None:
            self._init_reranker()

        # 만약 Reranker 로드가 불가능하면 BM25 점수로 정렬하여 반환
        if self.reranker_model is None or self.reranker_tokenizer is None:
            sorted_docs = sorted(candidates, key=lambda x: x.score, reverse=True)
            return sorted_docs[:top_k]

        import torch
        pairs = [[query, doc.title + ". " + doc.content] for doc in candidates]

        try:
            with self._rerank_lock:
                scores = []
                batch_size = 32
                with torch.no_grad():
                    for i in range(0, len(pairs), batch_size):
                        batch_pairs = pairs[i:i + batch_size]
                        inputs = self.reranker_tokenizer(
                            batch_pairs,
                            max_length=512,
                            padding=True,
                            truncation=True,
                            return_tensors="pt"
                        )
                        if torch.cuda.is_available() and self.device == "cuda":
                            inputs = {k: v.to("cuda") for k, v in inputs.items()}

                        logits = self.reranker_model(**inputs).logits.squeeze(-1)
                        batch_scores = logits.cpu().tolist()
                        if isinstance(batch_scores, float):
                            batch_scores = [batch_scores]
                        scores.extend(batch_scores)

            # 새 점수 부여 후 정렬
            for doc, score in zip(candidates, scores):
                doc.score = float(score)

            sorted_docs = sorted(candidates, key=lambda x: x.score, reverse=True)
            return sorted_docs[:top_k]

        except torch.cuda.OutOfMemoryError as e:
            print(f"\n[Warning] MedCPT Reranker CUDA OOM 감지 ({e}). 캐시를 즉시 비우고 BM25 점수로 안전하게 폴백합니다.")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            sorted_docs = sorted(candidates, key=lambda x: x.score, reverse=True)
            return sorted_docs[:top_k]
        except Exception as e:
            print(f"\n[Warning] MedCPT Reranker 추론 중 예외 발생 ({e}). BM25 점수로 안전하게 폴백합니다.")
            sorted_docs = sorted(candidates, key=lambda x: x.score, reverse=True)
            return sorted_docs[:top_k]

    def retrieve_and_rerank(self, query: str, top_k: Optional[int] = None, corpus: Optional[str] = None) -> List[RetrievedDocument]:
        """각 코퍼스에서 후보를 수집한 뒤 MedCPT로 최종 문헌을 선택한다."""
        top_k = top_k or self.config.rerank_top_k
        corpus = corpus or self.config.use_corpus
        candidates = self.search_bm25(query, k_per_corpus=self.config.bm25_candidate_k_per_corpus, corpus=corpus)
        return self.rerank(query, candidates, top_k=top_k)


    @staticmethod
    def format_for_prompt(docs: List[RetrievedDocument]) -> str:
        """CAMEC 프롬프트에 주입할 표준 컨텍스트 포맷으로 변환"""
        formatted_pieces = []
        for i, doc in enumerate(docs, 1):
            source_tag = f"[{doc.source.upper()}]"
            pmid_tag = f" (PMID: {doc.pmid})" if doc.pmid else ""
            formatted_pieces.append(
                f"[Document {i}] Source: {doc.title}{pmid_tag} {source_tag}\n"
                f"Content: {doc.content.strip()}"
            )
        return "\n\n".join(formatted_pieces)
