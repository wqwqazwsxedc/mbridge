from megatron.core import parallel_state as mpu
from mbridge import AutoBridge
import torch.distributed as dist
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from mbridge.core.util import unwrap_model
from mbridge.core.parallel_states import ParallelStates
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

HF_MODEL_PATH = "/capstor/store/cscs/swissai/infra01/models/Alignment/constitutional_ai/final_8b/Apertus-1.5-8B-SFT-RL-DPO-SDPO-Low-Less-Refuse-Feedback"

class ApertusBridgeTest:

    def __init__(self):
        tp, pp = self._init_pgroup()
        mpu.initialize_model_parallel(
            tensor_model_parallel_size=tp,
            pipeline_model_parallel_size=pp,
            context_parallel_size=1,
            expert_model_parallel_size=1,
        )
        model_parallel_cuda_manual_seed(192767)
        self.parallel_state = ParallelStates.get_parallel_state()
        print(self.parallel_state.cp_size)
    
    def _init_pgroup(self):
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", world_size=world_size, rank=rank)
        return world_size, 1

    def _get_input_pos_ids(self):
        text = "One morning, when Gregor Samsa woke from troubled dreams, he found himself transformed in his bed into a horrible vermin. He lay on his armour-like back, and if he lifted his head a little he could see his brown belly, slightly domed and divided by arches into stiff sections. The bedding was hardly able to cover it and seemed ready to slide off any moment"
        inputs = self.tokenizer(text, return_tensors="pt")
        input_ids = inputs["input_ids"].cuda()
        position_ids = (inputs["attention_mask"].cumsum(dim=-1) - 1).cuda()
        n = (input_ids.shape[-1] // self.parallel_state.tp_size) * self.parallel_state.tp_size
        input_ids = input_ids[..., :n]
        print(input_ids.shape)
        position_ids = position_ids[..., :n]
        return input_ids, position_ids

    def mock_fwd_megatron(self):
        self.bridge_model.eval()
        input_ids, position_ids = self._get_input_pos_ids()
        with torch.no_grad():
            output = self.bridge_model.forward(input_ids=input_ids, position_ids=position_ids, attention_mask = None)
        return output

    def mock_fwd_hf(self):
        input_ids, position_ids = self._get_input_pos_ids()
        with torch.no_grad():
            output = self.hf_model.forward(input_ids=input_ids, position_ids=position_ids, attention_mask=None)
        return output.logits

    def check_forward(self):
        tp_rank = mpu.get_tensor_model_parallel_rank()
        output_mega_tp = self.mock_fwd_megatron()
        tp_size = mpu.get_tensor_model_parallel_world_size()
        gathered = torch.empty(
            (tp_size, *output_mega_tp.shape), device="cuda", dtype=output_mega_tp.dtype
        )
        dist.all_gather_into_tensor(gathered, output_mega_tp, group=mpu.get_tensor_model_parallel_group())
        gathered = gathered.permute(1, 2, 3, 0).flatten(start_dim=-2)
        output_mega = gathered

        if (tp_rank == 0):
            output_hf = self.mock_fwd_hf()
            output_hf = output_hf.softmax(dim=-1)
            output_mega = output_mega.softmax(dim=-1)
            print(output_mega.shape, output_hf.shape)

            mean_l2_per_row_diff = torch.sqrt((output_mega - output_hf).square().mean(dim=-1))
            mean_l1_per_row_diff = torch.abs(output_mega-output_hf).mean(dim=-1)
            print(f"l2_loss: {mean_l2_per_row_diff}")
            print(f"l1_loss: {mean_l1_per_row_diff}")

    def run(self):
        self.bridge = AutoBridge.from_pretrained(HF_MODEL_PATH)
        self.bridge_model = self.bridge.get_model(weight_path=HF_MODEL_PATH)[0]
        self.tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_PATH)
        if (self.parallel_state.tp_rank == 0):
            self.hf_model = AutoModelForCausalLM.from_pretrained(
                HF_MODEL_PATH, dtype = torch.bfloat16, device_map="cuda", attn_implementation="flash_attention_2"
            )
        self.check_forward()
        dist.destroy_process_group()    


if __name__ == "__main__":
    test = ApertusBridgeTest()
    test.run()    