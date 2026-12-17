"""COMET: Commute-Order Mapping of Expected Topology for faithful data visualization.

Use from Python::

    from comet import COMET

    Y = COMET(n_components=2).fit_transform(X)
"""

from importlib.metadata import PackageNotFoundError, version

from .comet import COMET, fit_visualization

try:
    __version__ = version('comet-embed')
except PackageNotFoundError:  # running from a source checkout that is not installed
    __version__ = 'unknown'

__all__ = ['COMET', 'fit_visualization']
