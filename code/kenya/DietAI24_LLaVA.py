import os
import re
import json
import torch
from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration


class DietAI24:
    def __init__(
        self,
        model_name: str = "llava-hf/llava-v1.6-mistral-7b-hf",
        food_list_path: str = "../data/kenya/kenya_food_list.txt",
    ):
        self.device = torch.device("cpu")

        print(f"[DietAI24] Loading LLaVA model '{model_name}' on {self.device} ...")
        self.processor = LlavaNextProcessor.from_pretrained(model_name)
        self.model = LlavaNextForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
        ).to(self.device)

        kenyan_foods = self.load_food_list(food_list_path)
        self.system_prompt = (
            "You are a Kenyan food assistant. You can recognize Kenyan foods from images and "
            "estimate the weight of food portions in grams. For each task, always provide your "
            "output in the requested JSON format. If you are unsure, respond with weight_grams as appropriate. "
            "Here is a list of common Kenyan foods you know about:\n- "
            + "\n- ".join(kenyan_foods)
        )

        self.messages = [{"role": "system", "content": self.system_prompt}]
        self._last_user_text: str | None = None
        self._last_image_path: str | None = None
    def load_food_list(self, file_path: str):
        with open(file_path, "r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]

    def encode_image_to_base64(self, image_path):
        with open(image_path, "rb") as image_file:
            import base64
            return base64.b64encode(image_file.read()).decode("utf-8")

    def add_user_message(self, text, image_path=None):
        self._last_user_text = text
        self._last_image_path = image_path

        content = [{"type": "text", "text": text}]
        if image_path:
            content.append({"type": "image_path", "path": image_path})
        self.messages.append({"role": "user", "content": content})

    def _llava_generate(self, user_text: str, image_path: str | None, max_tokens: int = 500) -> str:
        if image_path:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "url": image_path},
                        {
                            "type": "text",
                            "text": self.system_prompt + "\n\n" + user_text,
                        },
                    ],
                },
            ]
        else:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": self.system_prompt + "\n\n" + user_text,
                        },
                    ],
                },
            ]

        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
            )

        text = self.processor.decode(output[0], skip_special_tokens=True)
        return text.strip()

    def _extract_json_str(self, text: str) -> str:
        text = text.strip()
        fence_match = re.search(r"```json\s*(\{.*?\})\s*```", text, re.S | re.I)
        if fence_match:
            candidate = fence_match.group(1).strip()
            try:
                json.loads(candidate)
                return candidate
            except Exception:
                pass
    
        for match in re.finditer(r"\{.*?\}", text, re.S):
            candidate = match.group(0)
            try:
                json.loads(candidate)
                return candidate
            except Exception:
                continue
    
        try:
            json.loads(text)
            return text
        except Exception:
            return text

    def get_response(self, max_tokens=500):
        if self._last_user_text is None:
            raise ValueError("No user message found. Call add_user_message() first.")

        raw_text = self._llava_generate(
            user_text=self._last_user_text,
            image_path=self._last_image_path,
            max_tokens=max_tokens,
        )
        json_like = self._extract_json_str(raw_text)

        self.messages.append({"role": "assistant", "content": json_like})
        return json_like

    def reset_conversation(self):
        self.messages = [{"role": "system", "content": self.system_prompt}]
        self._last_user_text = None
        self._last_image_path = None

    def recognize_food(self, image_path):
        self.add_user_message(
            (
                "Please identify the single most relevant Kenyan food shown in the image.\n"
                "\n"
                "Use the Kenyan food list in the system prompt as your label set.\n"
                "\n"
                "Provide your answer in the following JSON format with exactly these keys:\n"
                "{\n"
                '  "food_name": string,\n'
                '  "reasoning": string,\n'
                '  "confidence": number  // between 0 and 1\n'
                "}\n"
                "\n"
                "Labeling rules:\n"
                "- Always choose EXACTLY ONE food_name from the Kenyan food list in the system prompt.\n"
                "- If multiple foods are visible, choose the one that is visually dominant or central.\n"
                "- Packaged foods (for example dairy cups, milk cartons, juice boxes, soda bottles, snack bags,\n"
                "  bread loaves, etc.) should still be mapped to the closest item in the Kenyan food list.\n"
                "- Do NOT output null. If you are uncertain, choose the most likely food_name from the list,\n"
                "  instead of inventing a new name.\n"
                "- Do NOT output any food_name that is not in the Kenyan food list.\n"
                "Only a single food name. Do not list multiple food names."
            ),
            image_path=image_path,
        )
        return self.get_response()

    def estimate_weight(self, assumed_food=None, image_path=None):
        prompt = (
            f"Estimate the weight (in grams) of {assumed_food}. "
            "Use photographic cues (plate/utensils/hand/container/perspective) and typical portion sizes. "
            "Provide your answer in the following JSON format with exactly these keys:\n"
            "{\n"
            '  "weight_grams": number|null,\n'
            '  "reasoning": string,\n'
            '  "confidence": number  // between 0 and 1\n'
            "}\n"
            "Only a single numeric value for weight_grams (no ranges). Use null if truly unsure."
        )
        self.add_user_message(prompt, image_path=image_path)
        return self.get_response()
        