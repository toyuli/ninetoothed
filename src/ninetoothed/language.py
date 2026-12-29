import ast

from ninetoothed.symbol import Symbol

try:
    from triton.language.extra import libdevice
except ImportError:

    class _LibdeviceProxy:
        """Fallback symbolic namespace when Triton is not installed on the host."""

        def __getattr__(self, name: str):
            return attribute(f"libdevice.{name}")

    libdevice = _LibdeviceProxy()

__all__ = ["libdevice"]

LANGUAGE = "ninetoothed.language"


def call(func, *args, **kwargs):
    return Symbol(
        ast.Call(
            func=attribute(func).node,
            args=[Symbol(arg).node for arg in args],
            keywords=[
                ast.keyword(arg=kwarg, value=Symbol(kwargs[kwarg]).node)
                for kwarg in kwargs
            ],
        )
    )


def attribute(attr):
    return Symbol(ast.parse(f"{LANGUAGE}.{attr}", mode="eval").body)
