class AtmosError(Exception):
    pass


class ConfigError(AtmosError):
    pass


class PipelineError(AtmosError):
    pass


class DataMissingError(PipelineError):
    pass


class SchemaMismatchError(PipelineError):
    pass


class ParityError(PipelineError):
    pass


class LeakageError(PipelineError):
    pass
