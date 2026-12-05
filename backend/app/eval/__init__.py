"""Graph-quality evaluation.

Everything here reads a `GraphVersion` and produces numbers; nothing here is
called by the agent pipeline. Metric *definitions* (labels, how each number is
measured, what good looks like) live in `definitions.py` and are served to the
UI, so the explanation and the code that computes it stay in one package.
"""
