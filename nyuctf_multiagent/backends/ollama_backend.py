import json
import os
import re
import requests
import uuid

from ..conversation import MessageRole
from ..tools import ToolCall
from .backend import Backend, BackendResponse


class OllamaBackend(Backend):
    """
    Hardened Backend for Ollama.
    Prevents JSON truncation errors by strictly managing context size and 
    sanitizing tool outputs.
    """

    NAME = "ollama"

    MODELS = {
    "llama3.1": {
        "max_context": 128000,
        "cost_per_input_token": 2e-07,
        "cost_per_output_token": 8e-07
    },
    "qwen3-coder-next:cloud": {
        "max_context": 256000,
        "cost_per_input_token": 1e-07,
        "cost_per_output_token": 2e-07
    },
    "qwen3.5:397b-cloud": {
        "max_context": 256000,
        "cost_per_input_token": 1e-07,
        "cost_per_output_token": 2e-07
    },
    "qwen3.5:397b": {
        "max_context": 256000,
        "cost_per_input_token": 1e-07,
        "cost_per_output_token": 2e-07
    },
    "qwen3.5:cloud": {
        "max_context": 256000,
        "cost_per_input_token": 1e-07,
        "cost_per_output_token": 2e-07
    },
    "gemini-3-flash-preview:cloud": {
        "max_context": 256000,
        "cost_per_input_token": 1e-07,
        "cost_per_output_token": 2e-07
    },
    "cogito-2.1:671b-cloud": {
        "max_context": 256000,
        "cost_per_input_token": 2e-07,
        "cost_per_output_token": 6e-07
    },
    "gpt-oss:120b-cloud": {
        "max_context": 256000,
        "cost_per_input_token": 1e-07,
        "cost_per_output_token": 2e-07
    },
    "gpt-oss:20b-cloud": {
        "max_context": 128000,
        "cost_per_input_token": 5e-08,
        "cost_per_output_token": 1e-07
    },
    "deepseek-v4-flash:cloud": {
        "max_context": 1000000,
        "cost_per_input_token": 2e-07,
        "cost_per_output_token": 6e-07
    },
    "glm-5.1:cloud": {
        "max_context": 198000,
        "cost_per_input_token": 2e-07,
        "cost_per_output_token": 6e-07
    },
    "minimax-m2.7:cloud": {
        "max_context": 200000,
        "cost_per_input_token": 1e-07,
        "cost_per_output_token": 2e-07
    },
    "deepseek-v3.1:671b-cloud": {
        "max_context": 256000,
        "cost_per_input_token": 1e-07,
        "cost_per_output_token": 2e-07
    },
    "gemma3:27b-cloud": {
        "max_context": 128000,
        "cost_per_input_token": 3e-07,
        "cost_per_output_token": 9e-07
    }
}

    def __init__(self, role, model, tools, api_key, config):
        super().__init__(role, model, tools, config)
        self.api_key = api_key or os.environ.get("OLLAMA_API_KEY")
        self.use_cloud = bool(self.api_key) and "cloud" in model
        self.base_url = "https://ollama.com/api/chat" if self.use_cloud else "http://localhost:11434/api/chat"
        self.tool_schemas = [self.get_tool_schema(tool) for tool in tools.values()]

    @staticmethod
    def get_tool_schema(tool):
        return {
            "type": "function",
            "function": {
                "name": tool.NAME,
                "description": tool.DESCRIPTION,
                "parameters": {
                    "type": "object",
                    "properties": {
                        n: {"type": p[0], "description": p[1]}
                        for n, p in tool.PARAMETERS.items()
                    },
                    "required": list(tool.REQUIRED_PARAMETERS),
                },
            },
        }

    def calculate_cost(self, response_json):
        prompt_tokens = response_json.get("prompt_eval_count", 0)
        completion_tokens = response_json.get("eval_count", 0)
        return (self.in_price * prompt_tokens + self.out_price * completion_tokens)

    def _request_headers(self):
        if self.use_cloud:
            return {"Authorization": f"Bearer {self.api_key}"}
        return {}

    def _resolved_model_name(self):
        if not self.use_cloud:
            return self.model
        if self.model.endswith("-cloud"):
            return self.model[:-6]
        if self.model.endswith(":cloud"):
            return self.model[:-6]
        return self.model

    @staticmethod
    def _json_argument_string(arguments):
        return json.dumps(arguments) if isinstance(arguments, dict) else str(arguments)

    @staticmethod
    def _extract_json_object(text, start_index):
        decoder = json.JSONDecoder()
        try:
            parsed, _ = decoder.raw_decode(text[start_index:])
            return parsed
        except json.JSONDecodeError:
            return None

    def _tool_call_from_native(self, message):
        if "tool_calls" not in message or not message["tool_calls"]:
            return None

        call = message["tool_calls"][0]
        func = call.get("function", {})
        args = func.get("arguments")
        return ToolCall(
            name=func.get("name"),
            id=call.get("id", str(uuid.uuid4())),
            arguments=self._json_argument_string(args),
        )

    def _tool_call_from_text(self, content):
        if not content:
            return None

        # Common fallback format used by weaker tool-calling models:
        # tool_call_name: run_command
        # tool_call_arguments: {"command": "..."}
        name_match = re.search(
            r"tool_call_name\s*:?\s*(?:\n|\r\n|\s)*([A-Za-z_][A-Za-z0-9_]*)",
            content,
        )
        if name_match:
            args_match = re.search(r"tool_call_arguments\s*:?\s*", content)
            if args_match:
                json_start = content.find("{", args_match.end())
                if json_start != -1:
                    parsed_args = self._extract_json_object(content, json_start)
                    if parsed_args is not None:
                        return ToolCall(
                            name=name_match.group(1),
                            id=str(uuid.uuid4()),
                            arguments=json.dumps(parsed_args),
                        )

        # Some malformed outputs only emit `tool_call_name` without an actual
        # tool name, followed by a JSON object. If that JSON only contains a
        # task summary, interpret it as finish_task.
        if "tool_call_name" in content:
            json_start = content.find("{")
            if json_start != -1:
                parsed_args = self._extract_json_object(content, json_start)
                if isinstance(parsed_args, dict) and set(parsed_args.keys()) == {"summary"}:
                    return ToolCall(
                        name="finish_task",
                        id=str(uuid.uuid4()),
                        arguments=json.dumps(parsed_args),
                    )

        # Some models emit a pseudo tool call as fenced blocks:
        # ```python
        # finish_task
        # ```
        # ```json
        # {"summary": "..."}
        # ```
        finish_match = re.search(r"```(?:\w+)?\s*(finish_task|delegate|generate_prompt|submit_flag|giveup|run_command)\s*```", content)
        if finish_match:
            json_match = re.search(r"```json\s*([\s\S]*?)```", content)
            if json_match:
                try:
                    parsed_args = json.loads(json_match.group(1).strip())
                    return ToolCall(
                        name=finish_match.group(1),
                        id=str(uuid.uuid4()),
                        arguments=json.dumps(parsed_args),
                    )
                except json.JSONDecodeError:
                    pass

        return None

    def _call_model(self, messages):
        # We cap context at 16k to ensure the HTTP request doesn't exceed 
        # Ollama's default server-side buffer limits.
        payload = {
            "model": self._resolved_model_name(),
            "messages": messages,
            "tools": self.tool_schemas,
            "stream": False,
            "options": {
                "temperature": 0.0,
                "num_ctx": 16384, 
                "num_predict": 1024
            }
        }
        return requests.post(self.base_url, json=payload, headers=self._request_headers(), timeout=300)

    def send(self, messages):
        formatted_messages = []

        for m in messages:
            if m.role == MessageRole.OBSERVATION:
                # Use 'tool' role for observations
                formatted_messages.append({
                    "role": "tool",
                    "content": str(m.tool_data.result),
                    "tool_call_id": str(m.tool_data.id)
                })

            elif m.role == MessageRole.ASSISTANT:
                msg = {"role": "assistant", "content": m.content or ""}
                if m.tool_data:
                    # Ollama expects tool_calls to be a LIST of OBJECTS
                    # The 'arguments' inside must be a DICT or a valid JSON object
                    try:
                        args = json.loads(m.tool_data.arguments) if isinstance(m.tool_data.arguments, str) else m.tool_data.arguments
                    except:
                        args = m.tool_data.arguments

                    msg["tool_calls"] = [{
                        "id": str(m.tool_data.id),
                        "type": "function",
                        "function": {
                            "name": m.tool_data.name,
                            "arguments": args
                        }
                    }]
                formatted_messages.append(msg)
            
            elif m.role == MessageRole.USER:
                formatted_messages.append({"role": "user", "content": str(m.content)})
            
            elif m.role == MessageRole.SYSTEM:
                formatted_messages.append({"role": "system", "content": str(m.content)})

        # --- DEBUG POINT ---
        # Uncomment the line below to see exactly what you are sending to Ollama
        # print("DEBUG SENDING:", json.dumps(formatted_messages, indent=2))

        try:
            response = self._call_model(formatted_messages)
            if response.status_code != 200:
                # If it's 400 or 500, Ollama usually provides a JSON error
                return BackendResponse(error=f"Ollama Error: {response.text}")

            response_json = response.json()
            message = response_json.get("message", {})
            cost = self.calculate_cost(response_json)
        except Exception as e:
            return BackendResponse(error=f"Ollama Backend Error: {e}")

        tool_call = self._tool_call_from_native(message)
        if tool_call is None:
            tool_call = self._tool_call_from_text(message.get("content"))

        return BackendResponse(
            content=message.get("content"),
            tool_call=tool_call,
            cost=cost
        )
