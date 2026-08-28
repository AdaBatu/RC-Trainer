class ConfigError(ValueError):
    """Raised when an aircraft configuration is invalid."""


class GenerationError(RuntimeError):
    """Raised when an output cannot be generated safely."""

