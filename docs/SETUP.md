# 실행 안내

명령은 저장소 최상위 폴더에서 실행한다. 데이터 준비와 검색·평가는 Python 평가 환경에서, 언어모델 서빙은 별도의 vLLM 환경에서 수행한다. 모델 추론 없이 코드를 살펴볼 때에는 아래 도움말과 회귀 테스트만 실행하면 된다.

```bash
python verify_stage1.py --help
python run_4b_dual_full_pipeline.py --help
python -m unittest discover -s tests -v
```

## 1. 평가 환경

연구 서버의 평가 환경은 Linux, Python 3.11, OpenJDK 21, NVIDIA RTX A6000 48GB였다. CUDA와 호환되는 PyTorch를 설치하고 다음 명령을 실행한다. `requirements.txt`에는 연구 서버에서 확인한 평가 패키지 버전을 기재했다. `JAVA_HOME`은 JDK 21이 설치된 디렉터리를 가리켜야 한다.

```bash
python -m pip install -r requirements.txt
java -version
```

MedCPT는 처음 로드할 때 모델 허브에서 내려받는다. 이미 가중치를 내려받았다면 `MEDCPT_RERANKER`를 모델의 `config.json`과 가중치가 있는 디렉터리로 지정할 수 있다. [MedCPT Cross-Encoder](https://huggingface.co/ncbi/MedCPT-Cross-Encoder)

## 2. 평가 문항

| 논문 평가 분할 | 준비 방법 | 생성 파일 |
| --- | --- | --- |
| MedQA · 영어 4지선다 test | 원 배포본의 `questions/US/4_options/test.jsonl` 경로를 전달한다. | `data/medqa_test.json` (JSONL) |
| MedMCQA · validation | 공식 데이터의 0~3 정답 번호를 평가 코드가 사용하는 1~4로 바꾼다. | `data/medmcqa_test.json` (JSONL) |
| MMLU-Pro · test 중 Health | Health 문항을 선택하고 보기 목록에 A부터 기호를 부여한다. | `data/mmlu_pro_health_test.json` (JSON 배열) |

```bash
python tools/prepare_benchmarks.py medqa --medqa-input /path/to/questions/US/4_options/test.jsonl
python tools/prepare_benchmarks.py medmcqa
python tools/prepare_benchmarks.py mmlu_pro_health
```

MedQA의 정답은 `answer_idx`에 든 선택지 기호로 읽는다. 같은 문항의 `answer`에는 보통 선택지 본문이 들어 있다. MedMCQA와 MMLU-Pro 준비 명령은 Hugging Face의 `datasets` 패키지를 사용한다. 스크립트의 `--output-dir`로 경로를 바꾼 경우, 시스템 1에는 `MEDICAL_RAG_DATA_DIR`, 시스템 2에는 `--data_path`로 지정한다. [MedQA 배포처](https://github.com/jind11/MedQA) · [MedMCQA](https://huggingface.co/datasets/openlifescienceai/medmcqa) · [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro)

## 3. BM25 인덱스와 MedCPT

검색에는 세 코퍼스의 Pyserini Lucene 인덱스가 필요하다. 각 인덱스에 원래 청크의 `title`과 `content`가 저장되어 있어야 후보 문헌을 MedCPT에 전달할 수 있다. 기존 인덱스가 있다면 해당 폴더를 바로 지정한다.

```bash
export TEXTBOOKS_INDEX_PATH=/path/to/indexes/textbooks_pyserini
export STATPEARLS_INDEX_PATH=/path/to/indexes/statpearls_pyserini
export PUBMED_INDEX_PATH=/path/to/indexes/pubmed_pyserini
```

인덱스가 없다면 MedRAG 배포처에서 각 코퍼스의 청크를 준비한다. 각 JSONL 레코드의 `id`는 문서 식별자, `contents`는 BM25 색인 대상, `title`과 `content`는 재순위화에 쓸 원문이다. 아래 명령은 `/path/to/corpora/<코퍼스>/chunk/`의 JSONL로 저장소 기본 위치에 인덱스를 만든다. 이 기본 위치를 사용하면 위 세 환경변수 설정을 생략할 수 있다. [MedRAG 코퍼스 준비 안내](https://github.com/gzxiong/MedRAG)

```bash
for corpus in textbooks statpearls pubmed; do
  python -m pyserini.index.lucene \
    --collection JsonCollection \
    --input "/path/to/corpora/$corpus/chunk" \
    --index "indexes/${corpus}_pyserini" \
    --generator DefaultLuceneDocumentGenerator \
    --threads 8 --storeRaw
done
```

두 시스템은 BM25로 질의당 코퍼스별 후보 32개를 찾는다. 시스템 1의 일차 검색은 두 후보 목록을 합친 뒤 문항과 전체 보기를 기준으로 상위 4개를 고른다. 보충 검색에서는 두 시스템 모두 질의별로 2개씩 고르고 중복을 제거한다. 재순위화 실패 시에는 코드가 경고를 기록하고 BM25 점수를 사용하므로, 논문의 검색 조건을 재현할 때에는 로그에서 MedCPT 로딩과 재순위화가 성공했는지 확인한다.

## 4. 모델 서버

평가 코드는 OpenAI 호환 vLLM 서버에 로컬 HTTP 요청을 보낸다. 별도 서빙 환경에서 평가할 시스템에 해당하는 모델을 먼저 실행한다. 아래는 8,192토큰 문맥 길이로 실행하는 예시다. GPU 메모리 비율은 서버에 할당하는 비율이며 실제 사용 가능 메모리에 맞춰 정한다. [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) · [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) · [MedGemma-1.5-4B-IT](https://huggingface.co/google/medgemma-1.5-4b-it)

**시스템 1**은 Qwen3-8B 서버 하나를 사용한다.

```bash
vllm serve Qwen/Qwen3-8B --host 127.0.0.1 --port 8000 \
  --max-model-len 8192 --gpu-memory-utilization 0.75
```

**시스템 2**는 두 모델을 각각 별도 터미널에서 실행한다. MedGemma 가중치 사용에는 해당 모델 배포처의 접근 권한이 필요하다.

```bash
vllm serve google/medgemma-1.5-4b-it --host 127.0.0.1 --port 8000 \
  --max-model-len 8192 --gpu-memory-utilization 0.35
```

```bash
vllm serve Qwen/Qwen3-4B-Instruct-2507 --host 127.0.0.1 --port 8001 \
  --max-model-len 8192 --gpu-memory-utilization 0.35
```

## 5. 평가 실행

다음은 같은 MedQA 세 문항을 각각 실행하는 명령이다. 두 시스템은 각자 위의 서버 구성이 준비된 상태에서 실행한다.

```bash
python verify_stage1.py --data medqa --num_samples 3 --mode full \
  --engine vllm --vllm_host http://localhost:8000 --vllm_model Qwen/Qwen3-8B \
  --workers 3 --output result/system1_medqa_sample.jsonl --log result/system1_medqa_sample.txt
```

```bash
python run_4b_dual_full_pipeline.py --data_path data/medqa_test.json --limit 3 \
  --med_host http://localhost:8000 --qwen_host http://localhost:8001 \
  --workers 3 --output_file result/system2_medqa_sample.jsonl --log_file result/system2_medqa_sample.log
```

전체 평가에서는 시스템 1의 `--num_samples 3`을 `--all`로 바꾸고, 시스템 2의 `--limit 3`은 생략한다. 논문의 두 시스템은 모두 `--workers 32`로 최대 32문항을 동시에 처리했다. 다른 데이터셋은 시스템 1에서 `--data medmcqa` 또는 `--data mmlu_pro_health`를, 시스템 2에서 표에 해당하는 파일을 지정한다. 데이터셋·모델·설정이 바뀌면 새 출력 및 로그 경로를 사용한다.

문항이 끝날 때마다 결과가 JSONL에 추가된다. 같은 설정과 같은 출력 경로로 실행하면 저장된 문항을 기준으로 이어간다. 정답 수와 정확도는 [실험 결과](RESULTS.md)에서 모델 실행 없이도 볼 수 있다.
