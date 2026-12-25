from typing import List, Union

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch import Tensor, nn
from transformers import AutoModel, AutoTokenizer
from transformers.utils import is_flash_attn_2_available


class Qwen3Embedding(nn.Module):
    def __init__(
        self,
        model_name_or_path,
        instruction=None,
        use_fp16: bool = True,
        use_cuda: bool = True,
        max_length=8192,
        device="cpu",
        use_lora: bool = False,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
    ):
        super().__init__()
        torch_dtype = torch.float32 if not use_fp16 else torch.float16
        if instruction is None:
            instruction = (
                "Given a web search query, retrieve relevant passages or video"
            )
        self.instruction = instruction
        if is_flash_attn_2_available() and use_cuda:
            self.model = AutoModel.from_pretrained(
                model_name_or_path,
                trust_remote_code=True,
                attn_implementation="flash_attention_2",
                torch_dtype=torch_dtype,
            )
        else:
            self.model = AutoModel.from_pretrained(
                model_name_or_path,
                trust_remote_code=True,
                torch_dtype=torch_dtype,
            )
        if use_lora:
            target_modules = []
            for layer_num in range(27, 28):
                target_modules.extend(
                    [
                        f"{layer_num}.self_attn.q_proj",
                        f"{layer_num}.self_attn.v_proj",
                    ]
                )
            lora_config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=target_modules,
                lora_dropout=lora_dropout,
                bias="none",
                task_type="FEATURE_EXTRACTION",
            )
            self.model = get_peft_model(self.model, lora_config)
        if use_cuda and device != "cpu":
            self.model = self.model.to(device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path, trust_remote_code=True, padding_side="left"
        )
        self.max_length = max_length

    def last_token_pool(self, last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
        left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
        if left_padding:
            return last_hidden_states[:, -1]
        else:
            sequence_lengths = attention_mask.sum(dim=1) - 1
            batch_size = last_hidden_states.shape[0]
        return last_hidden_states[
            torch.arange(batch_size, device=last_hidden_states.device),
            sequence_lengths,
        ]

    def get_detailed_instruct(self, task_description: str, query: str) -> str:
        if task_description is None:
            task_description = self.instruction
        return f"Instruct: {task_description}\nQuery:{query}"

    def encode(
        self,
        sentences: Union[List[str], str],
        is_query: bool = False,
        instruction=None,
        dim: int = -1,
        max_length: int = -1,
    ):
        if isinstance(sentences, str):
            sentences = [sentences]
        if is_query:
            sentences = [
                self.get_detailed_instruct(instruction, sent) for sent in sentences
            ]
        if max_length == -1:
            inputs = self.tokenizer(
                sentences,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
        else:
            inputs = self.tokenizer(
                sentences,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
        inputs.to(self.model.device)
        model_outputs = self.model(**inputs)
        output = self.last_token_pool(
            model_outputs.last_hidden_state, inputs["attention_mask"]
        )
        if dim != -1:
            output = output[:, :dim]
        output = F.normalize(output, p=2, dim=1)
        return output
