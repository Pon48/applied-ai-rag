import time
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError

load_dotenv()
client = genai.Client()

def ask_llm_production(user_prompt: str, temperature: float = 0.0) -> str:
    models_to_try = ["gemini-3.5-flash-lite", "gemini-2.5-flash-lite", "gemini-3-flash-preview"]
    
    for model_name in models_to_try:
        start_time = time.perf_counter()
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=(
                        "You are a precise enterprise AI assistant. "
                        "Answer strictly based on facts. Keep it under 3 sentences."
                    ),
                    temperature=temperature,
                ),
            )
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            usage = response.usage_metadata
            print(
                f"[Success ({model_name}) | Latency: {elapsed_ms:.0f}ms | "
                f"In: {usage.prompt_token_count} toks | Out: {usage.candidates_token_count} toks]"
            )
            return response.text

        except APIError as e:
            print(f"[{model_name} busy/unavailable: {e.message} -> trying next model...]")
            
    raise RuntimeError("All models are currently busy. Try again in a minute.")

if __name__ == "__main__":
    answer = ask_llm_production("Why is exponential backoff important when calling LLM APIs?")
    print("\nResponse:\n", answer)
