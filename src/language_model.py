"""Local Hugging Face chat model with BATCHED generation (ported from the team notebook).
All experiments call one function, `generate`, which returns the text plus the prompt and
completion token counts needed for the equal-compute comparison."""
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig


@dataclass
class Generation:
    """One model reply with its cost."""
    text: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float          # this sequence's share of its batch's wall-clock time


class LocalCodeModel:
    """Loads a chat LLM once and generates replies for many chats at a time."""

    def __init__(self, model_name: str, max_new_tokens: int = 1024, batch_size: int = 64):
        """Load tokenizer and weights onto the GPU.

        Input:  model_name (str) - Hugging Face id, max_new_tokens (int) - per reply,
                batch_size (int) - sequences per model.generate() call.
        Output: None.
        """
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map="cuda")
        except TypeError:                       # older transformers: argument is called torch_dtype
            self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16,
                                                              device_map="cuda")
        self.model.eval()

    def generate(self, chats: List[List[Dict[str, str]]], n: int = 1, temperature: float = 0.0,
                 top_p: float = 0.95, seed: Optional[int] = None, batch_size: Optional[int] = None,
                 desc: str = "generate") -> List[List[Generation]]:
        """Generate replies for many chats. Qwen's default sampling settings (repetition penalty
        etc.) are replaced by explicit ones so every method uses the recorded decoding settings.

        Input:  chats (List[List[dict]]) - chat message lists, n (int) - replies per chat,
                temperature (float) - 0 means greedy (n must then be 1), top_p (float),
                seed (int, optional), batch_size (int, optional), desc (str) - progress label.
        Output: for each chat, a list of n Generation objects.
        """
        sample = temperature > 0
        assert sample or n == 1, "Greedy decoding returns one sequence; use temperature > 0 for n > 1."
        eos_ids = self.model.generation_config.eos_token_id
        eos_ids = set(eos_ids if isinstance(eos_ids, list) else [eos_ids])
        generation_config = GenerationConfig(
            max_new_tokens=self.max_new_tokens, do_sample=sample,
            temperature=temperature if sample else None, top_p=top_p if sample else None, top_k=None,
            num_return_sequences=n, eos_token_id=sorted(eos_ids), pad_token_id=self.tokenizer.pad_token_id)
        if seed is not None:
            torch.manual_seed(seed)

        prompts = [self.tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
                   for chat in chats]
        prompt_lengths = [len(self.tokenizer(prompt, add_special_tokens=False).input_ids) for prompt in prompts]
        order = sorted(range(len(prompts)), key=lambda index: -prompt_lengths[index])  # similar lengths share a batch
        prompts_per_batch = max(1, (batch_size or self.batch_size) // n)
        outputs: List[Optional[List[Generation]]] = [None] * len(prompts)
        for start in tqdm(range(0, len(order), prompts_per_batch), desc=desc):
            batch_indices = order[start:start + prompts_per_batch]
            encoded = self.tokenizer([prompts[index] for index in batch_indices], return_tensors="pt",
                                     padding=True, add_special_tokens=False).to(self.model.device)
            start_time = time.time()
            with torch.inference_mode():
                sequences = self.model.generate(**encoded, generation_config=generation_config)
            elapsed = time.time() - start_time
            new_token_ids = sequences[:, encoded["input_ids"].shape[1]:].tolist()
            for row, prompt_index in enumerate(batch_indices):
                generations = []
                for sample_index in range(n):
                    token_ids = new_token_ids[row * n + sample_index]
                    length = next((position + 1 for position, token in enumerate(token_ids) if token in eos_ids),
                                  len(token_ids))
                    generations.append(Generation(
                        text=self.tokenizer.decode(token_ids[:length], skip_special_tokens=True),
                        prompt_tokens=prompt_lengths[prompt_index], completion_tokens=length,
                        seconds=elapsed / (len(batch_indices) * n)))
                outputs[prompt_index] = generations
        return outputs
