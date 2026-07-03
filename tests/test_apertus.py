import os
import pytest
import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM, AutoTokenizer

from megatron.core import parallel_state as mpu
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from mbridge import AutoBridge
from mbridge.core.parallel_states import ParallelStates

HF_MODEL_PATH = "/capstor/store/cscs/swissai/infra01/models/Alignment/constitutional_ai/final_8b/Apertus-1.5-8B-SFT-RL-DPO-SDPO-Low-Less-Refuse-Feedback"

@pytest.fixture(scope="session", autouse=True)
def init_distributed():
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", world_size=world_size, rank=rank)
        
    if not mpu.is_initialized():
        mpu.initialize_model_parallel(
            tensor_model_parallel_size=world_size,
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
            expert_model_parallel_size=1,
        )
    model_parallel_cuda_manual_seed(192767)
    
    yield
    
    if dist.is_initialized():
        dist.destroy_process_group()

@pytest.fixture(scope="session")
def model_context():

    parallel_state = ParallelStates.get_parallel_state()
    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_PATH)
    
    bridge = AutoBridge.from_pretrained(HF_MODEL_PATH)
    bridge_model = bridge.get_model(weight_path=HF_MODEL_PATH)[0]
    bridge_model.eval()
    
    hf_model = None
    if mpu.get_tensor_model_parallel_rank() == 0:
        hf_model = AutoModelForCausalLM.from_pretrained(
            HF_MODEL_PATH, 
            torch_dtype=torch.bfloat16, 
            device_map="cuda", 
            attn_implementation="flash_attention_2" # use flash
        )
        hf_model.eval()
        
    return {
        "bridge_model": bridge_model,
        "hf_model": hf_model,
        "tokenizer": tokenizer,
        "tp_size": parallel_state.tp_size,
        "tp_rank": mpu.get_tensor_model_parallel_rank()
    }

def get_input_pos_ids(ctx):
    text = (
        "One morning, when Gregor Samsa woke from troubled dreams, he found himself "
        "transformed in his bed into a horrible vermin. He lay on his armour-like back..."
    )
    inputs = ctx["tokenizer"](text, return_tensors="pt")
    input_ids = inputs["input_ids"].cuda()
    position_ids = (inputs["attention_mask"].cumsum(dim=-1) - 1).cuda()

    n = (input_ids.shape[-1] // ctx["tp_size"]) * ctx["tp_size"]
    return input_ids[..., :n], position_ids[..., :n]

def test_apertus_forward_parity(model_context):
    ctx = model_context
    input_ids, position_ids = get_input_pos_ids(ctx)
    
    with torch.no_grad():
        output_mega_tp = ctx["bridge_model"].forward(
            input_ids=input_ids, position_ids=position_ids, attention_mask=None
        )
        
    gathered = torch.empty(
        (ctx["tp_size"], *output_mega_tp.shape), device="cuda", dtype=output_mega_tp.dtype
    )
    dist.all_gather_into_tensor(gathered, output_mega_tp, group=mpu.get_tensor_model_parallel_group())
    output_mega = gathered.permute(1, 2, 0, 3).flatten(start_dim=-2)    

    result = [None, None, None]
    if ctx["tp_rank"] == 0:
        with torch.no_grad():
            output_hf = ctx["hf_model"].forward(
                input_ids=input_ids, position_ids=position_ids, attention_mask=None
            ).logits
            
        output_hf = output_hf.log_softmax(dim=-1)
        output_mega = output_mega.log_softmax(dim=-1)
        
        max_logprob_diff = torch.abs(output_mega - output_hf).max().item()
        mean_l1_logprob_diff = torch.abs(output_mega - output_hf).mean().item()
        k = 16
        idx_mega = output_mega.topk(k).indices.squeeze().tolist()
        idx_hf = output_hf.topk(k).indices.squeeze().tolist()
        mean_top_agreement = 0
        for idx, (top_mega, top_hf) in enumerate(zip(idx_mega, idx_hf)):
            prob = len(set(top_mega) & set(top_hf)) / k
            mean_top_agreement = (mean_top_agreement * idx + prob) / (idx+1)
        result = [max_logprob_diff, mean_top_agreement, mean_l1_logprob_diff]
    dist.broadcast_object_list(result, src=0)
    assert result[0] < 2, f"check failed! max logprob diff is: {result[0]}"
    assert result[1] > 0.9, f"check failed! mean topk agreement: {result[1]}"
    assert result[2] <= 0.3, f"check failed! mean logprob diff is: {result[2]}"