#HEAD_NODE_IP="44.44.44.117"
#WORKER_NODE_IP="44.44.44.116"
#NCCL_IFNAME="enP2p1s0f0np1"
MODEL_PATH="/workspace/GenAI/Qwen3.6-35B-A3B"
IMAGE="vllm/vllm-openai:gb10-qwen36-dflash"

#export NCCL_IB_DISABLE=0
#export NCCL_SOCKET_IFNAME=${NCCL_IFNAME}
#export NCCL_MIN_NCHANNELS=4
#export NCCL_NSOCKS_PERTHREAD=2
#export NCCL_TIMEOUT=1800

#VLLM_SPARK_EXTRA_DOCKER_ARGS="-v /GenAI:/workspace/GenAI" ./spark-vllm-docker/launch-cluster.sh -t ${IMAGE} \
VLLM_SPARK_EXTRA_DOCKER_ARGS="-v /GenAI:/workspace/GenAI" ./spark-vllm-docker/launch-cluster.sh \
        exec vllm serve ${MODEL_PATH} \
        --host 0.0.0.0 \
        --port 8000 \
        --tensor-parallel-size 2 \
        --distributed-executor-backend ray \
        --trust-remote-code \
        --kv-cache-dtype fp8 \
        --gpu-memory-utilization 0.75 \
        --max-model-len 8192 \
        --enable-chunked-prefill \
        --enable-expert-parallel \
        --tool-call-parser qwen \
        --enforce-eager
