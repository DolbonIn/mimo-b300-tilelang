# MiMo B300 TileLang Lab

MiMo-V2.5-Pro-FP4-DFlash를 4×B300에서 TileLang 기반 커널과 SGLang 통합 경로로 실험하기 위한 **실험 누적형 구현 프로젝트**입니다.

이 저장소는 다음을 포함합니다.

- 실제 SGLang MoE runner extension point를 기준으로 한 TileLang MXFP4 MoE runner skeleton
- MiMo-V2.5-Pro-FP4-DFlash의 모델 상수, DFlash block, SWA window, MoE routing 조건을 코드화한 config
- MXFP4 packed uint8 + E8M0 scale reference implementation 및 테스트
- 실험 catalog, dry-run/run 기록 ledger, 결과 summarizer
- Nsight Systems / Nsight Compute 프로파일링 command generator
- 4×B300 persistent decode engine CUDA skeleton
- SGLang baseline / TileLang candidate / DFlash acceptance anomaly를 계속 누적 비교하는 결과 관리 체계

현재 상태는 **실험/구현 베이스라인 repo**입니다. 실제 B300, CUDA, TileLang, SGLang, FlashInfer가 있는 노드에서 단계별로 커널을 채워 넣고 실험 ledger를 누적하도록 설계했습니다.

## 빠른 시작

```bash
cd mimo-b300-tilelang
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
make test
make list-experiments
make dry-run EXP=M0_ACCEPT_SGLANG_BASELINE
make summarize
```

## B300 노드에서의 기본 실행 흐름

1. SGLang reference server를 먼저 실행합니다.
2. DFlash acceptance가 공개 수치와 맞는지 확인합니다.
3. MXFP4 dequant/reference가 SGLang과 bit-level 또는 tolerance 내로 맞는지 확인합니다.
4. FlashInfer `flashinfer_mxfp4` fused MoE를 reference로 두고 TileLang MoE GEMM을 교체 실험합니다.
5. Nsight Systems로 host launch gap과 GPU idle gap을 기록합니다.
6. Nsight Compute로 MoE GEMM, SWA attention, fused small ops를 따로 측정합니다.
7. 모든 실험 결과는 `runs/ledger.jsonl`에 append-only로 쌓습니다.

## SGLang reference command 예시

```bash
python scripts/make_sglang_command.py \
  --model-path XiaomiMiMo/MiMo-V2.5-Pro-FP4-DFlash \
  --tp 4 \
  --ep 4 \
  --attention-backend fa4 \
  --moe-runner-backend flashinfer_mxfp4 \
  --dflash
```

생성되는 명령은 설치한 SGLang 버전에 맞춰 `--help`로 확인한 뒤 고정하세요. 이 repo는 실험 재현성을 위해 command 자체도 ledger에 저장합니다.

## 핵심 디렉터리

```text
configs/                    실험 catalog와 기본 runtime config
docs/                       코드 감사, 실험 계획, SGLang patch 전략, B300 scheduling
src/mimo_b300_tilelang/      Python package
  kernels/                  TileLang 커널 skeleton/template
  sglang_ext/               SGLang extension patch skeleton
  experiments/              실험 catalog/ledger/summarizer
  profiling/                Nsight command builder
  runtime/                  SGLang command + runtime helpers
csrc/                       persistent engine CUDA skeleton
scripts/                    CLI scripts
runs/                       append-only 실험 ledger와 raw logs
reports/                    요약 리포트
```

## 결과 누적 원칙

- `runs/ledger.jsonl`은 append-only입니다.
- 각 run은 `experiment_id`, `git_sha`, `command`, `env`, `metrics`, `artifacts`, `decision`을 남깁니다.
- Nsight `.qdrep`, `.nsys-rep`, `.ncu-rep`는 `runs/artifacts/<run_id>/`에 저장합니다.
- 한 번의 최적화가 성능을 올리더라도 acceptance, greedy exactness, dequant correctness가 깨지면 reject합니다.

## GitHub 업로드

이 zip은 `.git` 히스토리를 포함합니다.

```bash
unzip mimo-b300-tilelang-project.zip
cd mimo-b300-tilelang
git remote add origin git@github.com:<YOUR_ORG>/mimo-b300-tilelang.git
git push -u origin main
```

또는 bundle을 사용할 수 있습니다.

```bash
git clone mimo-b300-tilelang.bundle mimo-b300-tilelang
cd mimo-b300-tilelang
git remote add origin git@github.com:<YOUR_ORG>/mimo-b300-tilelang.git
git push -u origin main
```
