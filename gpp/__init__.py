"""Shared code for the TerraMind-GPP workflow.

config     sites, bands, chip geometry, predictor lists
chips      chip grid around a tower, reading openEO downloads onto it, S2/S1 input selection
terramind  input standardisation and frozen TerraMind embedding
structure  BA x height target on the token grid (fine-tuning)
utils      logging, embedding window

The scripts in scripts/ import from here; each script is one pipeline step (see WORKFLOW.md).
"""
