from ctransformers import AutoModelForCausalLM
import os


class LocalLLM:
    def __init__(self, model_path: str = "models/mistral-7b-instruct-v0.2.Q4_K_M.gguf"):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}")

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            model_type="mistral",
            local_files_only=True,   
            context_length=2048,
            gpu_layers=0             
        )

    def generate_answer(self, query: str, context: list) -> str:
        prompt = (
            "[INST] You are an AI assistant answering exam questions strictly "
            "using the provided notes. Give clear, structured answers.\n\n"
            "Notes:\n"
            + "\n".join(context)
            + "\n\nQuestion:\n"
            + query
            + "\n[/INST]"
        )

        response = self.model(
            prompt,
            max_new_tokens=300,
            temperature=0.2
        )

        return response.strip()

