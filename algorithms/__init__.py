"""Feature selection algorithms package."""

from algorithms.registry import METHOD_REGISTRY, MethodSpec, get_method_spec, list_methods_by_category
from algorithms.filter_methods import run_filter_method
from algorithms.wrapper_methods import run_wrapper_method
from algorithms.embedded_methods import run_embedded_method
from algorithms.unsupervised_methods import run_unsupervised_method, run_pca_diagnostic

__all__ = [
    "METHOD_REGISTRY",
    "MethodSpec",
    "get_method_spec",
    "list_methods_by_category",
    "run_filter_method",
    "run_wrapper_method",
    "run_embedded_method",
    "run_unsupervised_method",
    "run_pca_diagnostic",
]
