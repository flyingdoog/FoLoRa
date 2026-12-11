#!/system/bin/sh
# One LoRA training run on the phone, the paper's final configuration: npu-gemm-server holds the frozen weights on the
# Hexagon NPU (Gated DeltaNet projections F16, the rest Q8_0) and computes their forward, recomputation and input
# gradient; the trainer (PyTorch on the CPU) runs everything else with the fused CPU ops and overlaps them with the NPU.
# supervise.sh restarts both after a crash; the trainer checkpoints every step and resumes bit-for-bit.
#
# Runs on the phone (after phone_setup.sh), in the background so that it survives the adb session:
#   adb shell "cd /data/local/tmp/folora && nohup sh train.sh <run name> <model dir> <train jsonl> [trainer args] \
#       > /dev/null 2>&1 &"
#   <model dir>   Hugging Face checkpoint (safetensors, bf16), e.g. models/Qwen3.5-4B
#   <train jsonl> chat records with the answer to learn, e.g. lamp/LaMP_3/train_k2.jsonl (tools/folora/lamp/)
# Default recipe: a fresh LoRA of rank 16 on every projection, one epoch, batches of 8 (1 x 8 accumulated), lr 1e-4,
# seed 0, loss on the answer only. Extra trainer args are appended (e.g. --rank 8, --threads 6, --stop-after 10).
# Output in runs/<run name>/: out/ (adapter, checkpoints), steps.jsonl (seconds, tokens, loss per step), server-*.log,
# train-*.log, sup.log, exit (0 when the trainer finished). Run again with the same name to resume after a stop.
# Env: F (default: this directory), NICE (5), OVERLAP (1), LOW_MEM_MB (1500), RESTART_MEM_MB (7000).
F=${F:-$(cd "$(dirname "$0")" && pwd)}
name=${1:?run name}; model=${2:?model dir}; data=${3:?train jsonl}; shift 3
case $model in /*) ;; *) model=$F/$model ;; esac
case $data in /*) ;; *) data=$F/$data ;; esac
d=$F/runs/$name
mkdir -p $d
sock=@folora-npu-gemm-$name
names=$F/runs/names-$(basename $model).txt
gdn=
case $(basename $model) in Qwen3.5-*) gdn="--fused-gdn 0" ;; esac
common="--base $model --train-file $data --init-lora= --bs 1 --grad-accum 8 --workers 0 --log-steps 1 --epochs 1 \
--seed 0 --answer-logits --fast-dropout 8 --attn eager --fast-conv $gdn --fast-lora-cast --fused-lora --fused-head"
export FOLORA_ENV=$F/env

# the server's projection list, once per model: the trainer writes it from the model's LoRA targets and exits
if [ ! -s $names ]; then
  (cd $F/code/trainer && sh $F/env/py.sh train_personal.py --base $model --train-file $data --init-lora= --bs 1 \
    --workers 0 --epochs 1 --out $F/runs/names-tmp --npu names \
    --npu-names $names) > $names.log 2>&1 || { echo "writing $names failed: see $names.log"; exit 1; }
fi

cat > $d/server.sh <<EOS
#!/system/bin/sh
cd $F
export LD_LIBRARY_PATH=$F/lib ADSP_LIBRARY_PATH=$F/lib
exec $F/bin/npu-gemm-server --model $model --names $names --socket $sock --dev HTP0 \
  --type-rule linear_attn=f16,default=q8_0 --max-tokens 2048 --probe-strict
EOS
cat > $d/trainer.sh <<EOS
#!/system/bin/sh
cd $F/code/trainer
exec env FOLORA_ENV=$F/env NPU_TIMEOUT=900 NPU_BWD= NPU_FAST=1 NPU_OVERLAP=${OVERLAP:-1} \
  UNDERSTUDY_OPS=$F/code/cpu_ops/lib/understudy_ops_arm.so nice -n ${NICE:-5} \
  sh $F/env/py.sh train_personal.py $common $* --out $d/out --step-log $d/steps.jsonl \
  --npu $sock --npu-names $names --save-steps 1 --save-total 3 --resume auto
EOS
rm -f $d/exit
touch $d/.on
MAX_RESTARTS=${MAX_RESTARTS:-2} LOW_MEM_MB=${LOW_MEM_MB:-1500} RESTART_MEM_MB=${RESTART_MEM_MB:-7000} \
  exec sh $F/supervise.sh $d
