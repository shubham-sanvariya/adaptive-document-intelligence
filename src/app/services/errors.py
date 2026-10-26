class OllamaError(Exception):
    """Base class for all Ollama-related failures."""


class OllamaUnavailableError(OllamaError):
    """Ollama couldn't be reached (connection failed, timed out, etc.)."""


class OllamaBadResponseError(OllamaError):
    """Ollama returned an unexpected or malformed response."""