class RAGError(Exception):
    """Base application error."""


class ConfigurationError(RAGError):
    """Raised when environment or dependency configuration is invalid."""


class IngestionError(RAGError):
    """Raised when a document cannot be parsed or indexed."""


class RetrievalError(RAGError):
    """Raised when retrieval cannot be completed."""


class GenerationError(RAGError):
    """Raised when answer generation fails."""
