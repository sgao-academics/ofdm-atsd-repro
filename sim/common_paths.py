# -*- coding: utf-8 -*-
"""Output directory, resolved relative to this file so a clone runs anywhere."""
import os

RESULTS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
