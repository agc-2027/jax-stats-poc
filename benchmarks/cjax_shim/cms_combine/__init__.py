"""Minimal stand-in for the `cms_combine` module of the pip `higgs-combine-tool` package.

combine-jax locates Combine's headers and library through `cms_combine.cli.runtime_environment()`.
The conda-forge `cms-combine` build ships the same library as a .dylib on macOS, while combine-jax
looks for `libHiggsAnalysisCombinedLimit.so`; we expose a symlink. Only used for benchmarks.
"""
