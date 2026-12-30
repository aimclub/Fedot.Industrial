"""One layout decision for both supported FEDOT module trees."""
from importlib.util import find_spec

# Do not catch import failures inside a strategy or one of its dependencies.
SPLIT_OPERATIONS = find_spec("fedot.core.operations.strategies") is not None
