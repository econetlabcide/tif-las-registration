"""
tif_las_registration
=====================

Geometric registration pipeline for a TIF (NDVI orthomosaic) <-> LAS (3D point
cloud), designed to achieve the highest possible spatial correspondence
accuracy BEFORE transferring NDVI to each point of the cloud.

Run independently for each epoch (pre-burn / post-burn).
See pipeline.py for the command-line orchestrator and README.md for
the full explanation of each stage.
"""

__version__ = "0.1.0"
