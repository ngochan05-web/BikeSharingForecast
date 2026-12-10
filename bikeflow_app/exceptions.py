"""Typed failures exposed by application services."""


class ApplicationServiceError(Exception):
    """Base class for safe, user-presentable application errors."""


class ContractError(ApplicationServiceError):
    pass


class InputValidationError(ApplicationServiceError):
    pass


class ArtifactError(ApplicationServiceError):
    pass


class AuthorizationDenied(ApplicationServiceError):
    pass


class ModelUnavailable(ApplicationServiceError):
    pass


class PredictionOutputError(ApplicationServiceError):
    pass


class DecisionPendingError(ApplicationServiceError):
    pass


class ExportPolicyPending(ApplicationServiceError):
    pass

