import json
import re
from typing import Type, TypeVar, Optional, Dict, Any
from pydantic import BaseModel, ValidationError
import ollama

from config.settings import settings

T = TypeVar("T", bound=BaseModel)

class LLMService:
    """
    Lightweight, reusable local LLM service communicating directly with Ollama.
    Enforces temperature=0.0 and Pydantic validation for structured outputs.
    Includes clean JSON extraction and retry logic for compact 1B models like llama3.2:1b.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None,
        client: Optional[ollama.Client] = None
    ):
        self.base_url = base_url or settings.ollama_base_url
        self.model_name = model_name or settings.llm_model
        # Use provided client (e.g. for mock testing) or create default local Ollama client
        self.client = client or ollama.Client(host=self.base_url)

    @staticmethod
    def extract_json_from_text(raw_text: str) -> str:
        """
        Extracts JSON content enclosed in markdown code fences or raw curly braces.
        Essential for small models that may prepend or append short conversational text.
        """
        text = raw_text.strip()
        
        # 1. Check for markdown code fence ```json ... ```
        fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
        if fence_match:
            return fence_match.group(1).strip()

        # 2. Check for outermost JSON object { ... }
        brace_match = re.search(r"(\{[\s\S]*\})", text)
        if brace_match:
            return brace_match.group(1).strip()

        return text

    def generate_structured(
        self,
        prompt: str,
        response_model: Type[T],
        system_instruction: Optional[str] = None,
        max_retries: int = 2
    ) -> T:
        """
        Generates text using local Ollama model, parses JSON, and validates into Pydantic schema.
        Retries up to max_retries if output fails parsing or schema validation.
        """
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})

        last_error = None
        for attempt in range(max_retries + 1):
            try:
                response = self.client.chat(
                    model=self.model_name,
                    messages=messages,
                    options={
                        "temperature": settings.temperature,
                    },
                    format="json"  # Enable Ollama JSON mode
                )
                
                content = response.get("message", {}).get("content", "")
                if not content:
                    raise ValueError("Received empty response from local LLM.")

                clean_json_str = self.extract_json_from_text(content)
                parsed_data = json.loads(clean_json_str)

                # Validate against target Pydantic model
                return response_model.model_validate(parsed_data)

            except (json.JSONDecodeError, ValidationError, ValueError) as err:
                last_error = err
                # Provide feedback in prompt for next attempt if retrying
                if attempt < max_retries:
                    messages.append({"role": "assistant", "content": content if 'content' in locals() else ""})
                    messages.append({
                        "role": "user",
                        "content": f"The response was not valid JSON for the schema. Error: {str(err)}. Return strictly valid JSON only."
                    })
            except Exception as e:
                raise ConnectionError(
                    f"Failed to communicate with local Ollama service at {self.base_url}: {str(e)}"
                )

        raise ValueError(
            f"Failed to produce valid {response_model.__name__} after {max_retries + 1} attempts. Error: {last_error}"
        )

