# from __future__ import annotations
from dataclasses import dataclass
from sprite_style_diagnostics.constants import W_LATERAL, W_DIAGONAL, weighted_adjacencies

import numpy as np
import networkx as nx
from sklearn.cluster import AgglomerativeClustering

class RampExtractor:
    """
    Stateless engine to be created ONCE with config.
    Can reuse across sets of Sprites.
    """
    @dataclass(frozen=True, slots=True, kw_only=True)
    class Config:
        """Config."""
        # Graph construction
        spatial_adjacency: bool = True
        w_adjacency: float = 0.02

        color_similarity: bool = True
        w_similarity: float = 0.08

        contour_continuity: bool = True
        w_contour: float = 0.25

        w_adjsim: float = 1.0

        # Ramp extraction
        meaningfulness: bool = True
        smoothness: bool = True
        monotonicity: bool = True
        light_to_dark: bool = True
        max_length: int = 25

        # Validity
        min_step_distance: float = 0.02
        #max_step_distance: float = 0.98
        max_step_difference: float = 0.2
        max_step_angle: float = 45

        # Scoring
        step_size_penalty_threshold: float = 0.1
        w_length_bonus: float = 0.3

        # Filtering
        cull_noncontiguous_subsequences : bool = True
        cluster_distance_threshold : float = 3

    def __init__(self, config: RampExtractor.Config):
        self.config = config

    def update_config(config: RampExtractor.Config):
        """Update config."""
        self.config = config

    def extract_ramps(sprites):
        """The whole shebang."""
        sprite_batch = np.asarray(sprites)

        # Create padded version to handle boundary checks automatically
        batch_ids = np.stack([sprite.id_arr for sprite in sprite_batch], axis=0)
        padded_ids = np.pad(sprites.id_arr, pad_width=1, mode='constant', constant_values=-1)

        # Shift arrays to align neighbors
        center = padded_ids[1:-1, 1:-1]              # Center pixels u
        right  = padded_ids[1:-1, 2:]                 # Neighbors v (di=0, dj=1)
        down   = padded_ids[2:, 1:-1]                 # Neighbors v (di=1, dj=0)
        diag   = padded_ids[2:, 2:]                   # Neighbors v (di=1, dj=1)

        # Mask valid adjacent pairs (u != -1, v != -1, u != v)
        valid_mask = (center != -1) & (right != -1) & (center != right)

        u_pairs = center[valid_mask]
        v_pairs = right[valid_mask]

        # Accumulate adjacency counts into an (N, N) matrix instantly:
        N = len(sprite.palette.rgb)
        adj_matrix = np.zeros((N, N), dtype=np.float32)

        # Vectorized 2D bin accumulation using np.add.at
        np.add.at(adj_matrix, (u_pairs, v_pairs), 1.0)
        np.add.at(adj_matrix, (v_pairs, u_pairs), 1.0)  # Symmetric





        graph_list = 

    