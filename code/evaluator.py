import os
from dotenv import load_dotenv
from openai import OpenAI

class Evaluator:
    def __init__(self, model="gpt-4o"):
        load_dotenv()
        self.model = model
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.system_message = (
            "You are an expert food recognition evaluator. Your job is to judge whether two provided food names "
            "refer to the same actual food item or dish in the context of a food recognition task. "
            "Consider local naming conventions, spelling variations, and synonyms. "
            "If they are different spellings or synonyms for the same food, return 1. "
            "If they are different foods, return 0. "
            "Respond ONLY with 1 (match) or 0 (no match). No other text."
        )

    def compare(self, food_name_infer, food_name_label):
        prompt = (
            f"Correct food name (ground truth): {food_name_infer}\n"
            f"AI recognized food label: {food_name_label}\n"
            "Is this a successful match? Respond ONLY with 1 or 0."
        )
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_message},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=1,
                temperature=0,
            )
            answer = response.choices[0].message.content.strip()
            return 1 if answer == '1' else 0
        except Exception as e:
            print(f"Error: {e}")
            return 0
