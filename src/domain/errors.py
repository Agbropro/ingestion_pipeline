"""Domain-specific errors."""


class PipelineError(Exception):
    """Base error for expected pipeline failures."""


class ConfigError(PipelineError):
    """Report invalid application configuration."""


class PathError(PipelineError):
    """Report an unsafe or invalid path."""


class StateError(PipelineError):
    """Report an invalid workflow transition."""


class ExportError(PipelineError):
    """Report a dataset export failure."""
