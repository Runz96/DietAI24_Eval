import os
import base64
import json
from dotenv import load_dotenv

import torch
from transformers import AutoModelForCausalLM
from deepseek_vl2.models import DeepseekVLV2Processor, DeepseekVLV2ForCausalLM
from deepseek_vl2.utils.io import load_pil_images

class DietAI24:
    def __init__(self, model_name, food_list_path="../data/kenya/kenya_food_list.txt"):
        load_dotenv()
        self.model_id = model_name or "deepseek-ai/deepseek-vl2-tiny"

        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "mps" else torch.float32
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

        self.processor = DeepseekVLV2Processor.from_pretrained(self.model_id)
        self.tokenizer = self.processor.tokenizer
        self.model = DeepseekVLV2ForCausalLM.from_pretrained(
            self.model_id,
            trust_remote_code=True,
        ).to(self.dtype).to(self.device).eval()

        # Load food list and build a general-purpose system prompt
        kenyan_foods = self.load_food_list(food_list_path)
        system_prompt = (
            "You are a Kenyan food assistant. You can recognize Kenyan foods from images and estimate the weight "
            "of food portions in grams. For each task, always provide your output in the requested JSON format. "
            "If you are unsure, respond with null for food name or weight as appropriate. "
            "Here is a list of common Kenyan foods you know about:\n- " +
            "\n- ".join(kenyan_foods)
        )
        self.system_prompt = system_prompt
        self.messages = []

    def load_food_list(self, file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]

    def encode_image_to_base64(self, image_path):
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")

    def reset_conversation(self):
        self.messages = []
        
    def add_user_message(self, text, image_path=None):
        if image_path:
            content = f"<image>\n{text}"
            msg = {"role": "<|User|>", "content": content, "images": [image_path]}
        else:
            msg = {"role": "<|User|>", "content": text, "images": []}
        self.messages.append(msg)

    def _generate(self, max_tokens=500):
        conv = list(self.messages)
        if not conv or conv[-1].get("role") != "<|Assistant|>":
            conv.append({"role": "<|Assistant|>", "content": ""})

        pil_images = load_pil_images(conv)
    
        prepare_inputs = self.processor(
            conversations=conv,
            images=pil_images,
            force_batchify=True,
            system_prompt=self.system_prompt,
            inference_mode=True,
        ).to(self.model.device)

        inputs_embeds = self.model.prepare_inputs_embeds(**prepare_inputs)
        generate_fn = getattr(self.model, "generate", None)
        if generate_fn is None:
            generate_fn = self.model.language_model.generate
            
        outputs = generate_fn(
            inputs_embeds=inputs_embeds,
            attention_mask=prepare_inputs.attention_mask,
            pad_token_id=self.tokenizer.eos_token_id,
            bos_token_id=getattr(self.tokenizer, "bos_token_id", None),
            eos_token_id=self.tokenizer.eos_token_id,
            max_new_tokens=max_tokens,
            do_sample=False,
            use_cache=True,
        )
    
        text = self.tokenizer.decode(
            outputs[0].detach().cpu().tolist(), 
            skip_special_tokens=True
        ).strip()

        self.messages.append({"role": "<|Assistant|>", "content": text})
        return text
        
    def get_response(self, max_tokens=500):
        return self._generate(max_tokens=max_tokens)

    def recognize_food(self, image_path):
        self.add_user_message(
            (
                "Please identify the most relevant Kenyan food shown in the image."
                "First, try to match the food to one from the provided list of common Kenyan foods (see system prompt)."
                "If you cannot find a match from the list, you may use your own knowledge of Kenyan cuisine."
                "Provide your answer in the following JSON format with exactly these keys:\n"
                '{\n'
                '  "food_name": string|null,\n'
                '  "reasoning": string,\n'
                '  "confidence": number  // between 0 and 1\n'
                '}\n'
                "Only a single food name. Do not list multiple food names. Use null if unsure."
            ),
            image_path=image_path
        )
        return self.get_response(max_tokens=600)

    def estimate_weight(self, assumed_food=None, image_path=None):
        target = assumed_food if (assumed_food is not None and str(assumed_food).lower() != "null") else "the visible portion"
        prompt = (
            f"Estimate the weight (in grams) of {assumed_food}."
            "Use photographic cues (plate/utensils/hand/container/perspective) and typical portion sizes."
            "Provide your answer in the following JSON format with exactly these keys:\n"
            '{\n'
            '  "weight_grams": number|null,\n'
            '  "reasoning": string,\n'
            '  "confidence": number  // between 0 and 1\n'
            '}\n'
            "Only a single numeric value for weight_grams (no ranges). Use null if truly unsure."
        )
        self.add_user_message(prompt, image_path=image_path)
        return self.get_response(max_tokens=600)