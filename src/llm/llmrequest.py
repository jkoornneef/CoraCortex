from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

# --- Configuration & Models ---

@dataclass
class ProviderConfig:
    base_url: str | None
    api_key: str
    default_model: str

PROVIDERS = {
    "ollama": ProviderConfig(
        os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        "ollama",
        os.getenv("OLLAMA_MODEL", "llama3.1")
    ),
    "openai": ProviderConfig(
        None, 
        os.getenv("OPENAI_API_KEY", ""),
        os.getenv("OPENAI_MODEL", "gpt-4o")
    ),
}

# --- Utilities ---

def load_prompt(path: str | Path, **tokens: str) -> str:
    """Reads a file and replaces #TOKEN#, %TOKEN%, or \bTOKEN\b with values."""
    template = Path(path).read_text(encoding="utf-8")

    # This regex matches #key#, %key%, or the key as a whole word
    def replace(match):
        raw = match.group(0)
        # Extract the core word from %word% or #word#
        key = raw.strip("%#")
        return tokens.get(key, raw)

    # Replace tokens
    pattern = re.compile(r"[%#][\w]+[%#]|\b" + "|".join(re.escape(k) for k in tokens) + r"\b")
    content = pattern.sub(replace, template)

    # Validation: Check for leftover #/% tokens
    if leftovers := re.findall(r"[%#][\w]+[%#]", content):
        raise KeyError(f"Unreplaced tokens in '{path}': {set(leftovers)}")
    
    return content

def load_attachments(paths: list[str | Path], ignore_missing: bool = True) -> list[dict]:
    """Loads images or text files as LLM-ready dictionary objects."""
    supported_images = {".png", ".jpg", ".jpeg", ".tiff", ".gif", ".webp"}
    attachments = []

    for path in (Path(p) for p in paths):
        if not path.exists():
            if ignore_missing: continue
            raise FileNotFoundError(f"Missing: {path}")

        ext = path.suffix.lower()
        
        if ext in supported_images:
            mime = mimetypes.guess_type(path)[0] or "image/jpeg"
            b64_data = base64.b64encode(path.read_bytes()).decode("utf-8")
            attachments.append({
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{b64_data}"}
            })
        else:
            try:
                attachments.append({"type": "text", "text": path.read_text(encoding="utf-8")})
            except UnicodeDecodeError:
                raise ValueError(f"Unsupported binary file: {path.name}")

    return attachments

# --- Core Agent Class ---

class ChatAgent:
    def __init__(self, provider: str = "ollama", model: str | None = None):
        conf = PROVIDERS.get(provider)
        if not conf:
            raise ValueError(f"Unknown provider: {provider}")
        if provider == "openai" and not conf.api_key:
            raise ValueError("OPENAI_API_KEY not set.")

        self.client = OpenAI(base_url=conf.base_url, api_key=conf.api_key)
        self.model = model or conf.default_model
        self.max_iterations = int(os.getenv("MAX_TOOL_ITERATIONS", "10"))

    def _build_payload(self, prompt: str, system: str | None, history: list, attachments: list) -> list:
        messages = [{"role": "system", "content": system}] if system else []
        messages.extend(history or [])
        
        if attachments:
            user_content = [{"type": "text", "text": prompt}] + attachments
            messages.append({"role": "user", "content": user_content})
        else:
            messages.append({"role": "user", "content": prompt})
            
        return messages

    def run(
        self, 
        prompt: str, 
        system: str | None = None,
        history: list | None = None,
        attachments: list | None = None,
        tools: list | None = None,
        handlers: dict[str, Callable] | None = None,
        temperature: float = 0.2
    ) -> tuple[str, list]:
        
        messages = self._build_payload(prompt, system, history, attachments)
        
        for _ in range(self.max_iterations):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools,
                tool_choice="auto" if tools else None,
                temperature=temperature
            )
            
            msg = response.choices[0].message
            messages.append(msg.model_dump(exclude_unset=True))

            if not msg.tool_calls:
                return msg.content or "", messages

            if not handlers:
                raise RuntimeError("Tool calls requested but no handlers provided.")

            for tool in msg.tool_calls:
                func_name = tool.function.name
                args = json.loads(tool.function.arguments)
                
                try:
                    handler = handlers.get(func_name)
                    result = handler(args) if handler else f"Error: Tool {func_name} not found"
                    output = json.dumps(result) if not isinstance(result, str) else result
                except Exception as e:
                    output = json.dumps({"error": str(e)})

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool.id,
                    "content": output
                })

        raise RuntimeError("Maximum tool iterations reached.")

# --- Simple Entry Points ---

def run_prompt(user_message: str, **kwargs) -> str:
    agent = ChatAgent(provider=kwargs.pop("provider", "ollama"), model=kwargs.pop("model", None))
    answer, _ = agent.run(user_message, **kwargs)
    return answer

def run_turn(user_message: str, **kwargs) -> tuple[str, list]:
    agent = ChatAgent(provider=kwargs.pop("provider", "ollama"), model=kwargs.pop("model", None))
    return agent.run(user_message, **kwargs)

# ---------------------------------------------------------------------------
# Stateful conversation session
# ---------------------------------------------------------------------------

class Conversation:
    """Manages the state of a single chat session."""
    
    def __init__(self, agent: ChatAgent, system_prompt: str | None = None):
        self.agent = agent
        self.system_prompt = system_prompt
        self.history: list[dict] = []

    def add_message(self, role: str, content: str):
        """Manually add a message to history (e.g. from a DB)."""
        self.history.append({"role": role, "content": content})

    def say(
        self, 
        user_message: str, 
        attachments: list[dict] | None = None,
        **kwargs
    ) -> str:
        """Sends a message and updates internal history automatically."""
        response, updated_history = self.agent.run(
            prompt=user_message,
            system=self.system_prompt,
            history=self.history,
            attachments=attachments,
            **kwargs
        )
        
        # Update our internal state with the new turns (user message + tool calls + assistant response)
        # We only take the new parts of the history
        new_entries = updated_history[len(self.history) + (1 if self.system_prompt and not self.history else 0):]
        self.history.extend(new_entries)
        
        return response

    def clear(self):
        self.history = []

    @property
    def last_response(self) -> str | None:
        for msg in reversed(self.history):
            if msg["role"] == "assistant" and msg.get("content"):
                return msg["content"]
        return None


# # Setup
# agent = ChatAgent(provider="openai")
# chat = Conversation(agent, system_prompt="You are a helpful assistant.")
# 
# # Loop
# while True:
#     user_input = input("> ")
#     # The 'history' is updated automatically inside the class
#     answer = chat.say(user_input) 
#     print(f"AI: {answer}")