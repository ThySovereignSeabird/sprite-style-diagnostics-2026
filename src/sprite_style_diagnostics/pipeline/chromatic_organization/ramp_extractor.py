# from __future__ import annotations
from dataclasses import dataclass

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from helmlab import Helmlab
hl = Helmlab()

from sprite_style_diagnostics.pipeline.sprite import SpriteCorpus
from sprite_style_diagnostics.constants import weighted_adjacencies, lateral_adjacencies
from sprite_style_diagnostics.spatial_utils import batch_slice_in_direction, assign_shifted_bool
from sprite_style_diagnostics.visualization_utils import print_conngraph


class RampExtractor:
    """
    Stateless engine to be created ONCE with config.
    Can be reused across SpriteCorpus.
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
        cull_noncontiguous_subsequences: bool = True
        cluster_distance_threshold: float = 3


    def __init__(self, config: RampExtractor.Config = None):
        self.config = self.Config() if config is None else config


    def update_config(self, config: RampExtractor.Config):
        """Update config."""
        self.config = config


    def extract_ramps(
            self,
            sprites: SpriteCorpus,
            display_graph_id: int = None,
            display_ramps_id: int = None
        ) -> np.ndarray:
        """The whole shebang."""

        # Graph construction
        adjacency_matrix = self._extract_adjacencies(sprites)
        similarity_matrix = self._extract_similarities(sprites)
        contour_matrix = self._extract_contours(sprites)

        a_term = self.config.w_adjacency * adjacency_matrix
        s_term = self.config.w_similarity * similarity_matrix
        c_term = self.config.w_contour * contour_matrix
        bonus_term = (adjacency_matrix + contour_matrix) * similarity_matrix

        weight_matrix = a_term + s_term + c_term + bonus_term

        # Graph culling
        valid_edges = self._extract_valid_edges(weight_matrix, similarity_matrix,)
        if display_graph_id is not None:
            print_conngraph(
                sprites.palettes.sizes[display_graph_id],
                sprites.palettes.rgbs[display_graph_id],
                adjacency_matrix[display_graph_id],
                similarity_matrix[display_graph_id],
                contour_matrix[display_graph_id],
                weight_matrix[display_graph_id],
                valid_edges[display_graph_id]
            )

        # --------------------------

        # Ramp extraction


        # Validity


        # Scoring


        # Filtering


        if display_ramps_id is not None:
            ...

        return #ramps


    def _extract_adjacencies(self, sprites: SpriteCorpus, exponent=1):
        B = sprites.corpus_size
        N = sprites.max_palette_size
        id_arrs = sprites.id_arrs  # Shape: (B, H, W)
        _, H, W = id_arrs.shape

        adjacency_matrix = np.zeros((B, N, N), dtype=np.float32)
        if not self.config.spatial_adjacency:
            return adjacency_matrix

        b_list, u_list, v_list, w_list = [], [], [], []
        u_i_list, u_j_list = [], []
        for di, dj, weight in weighted_adjacencies:
            u_pixels, v_pixels = batch_slice_in_direction(id_arrs, di, dj)

            valid = (u_pixels != -1) & (v_pixels != -1) & (u_pixels != v_pixels)
            if not np.any(valid):
                continue

            # Get batch idx, u coords, color ids for all valid adjacencies
            b_idx, u_is, u_js = np.where(valid)
            #b_nodes = np.broadcast_to(batch_idx, u_ids.shape)[valid]
            u_ids = u_pixels[valid]
            v_ids = v_pixels[valid]

            b_list.append(b_idx)
            u_i_list.append(u_is)
            u_j_list.append(u_js)
            u_list.append(u_ids)
            v_list.append(v_ids)
            w_list.append(np.full_like(u_ids, weight, dtype=np.float32))
            #np.add.at(adjacency_matrix, (b_nodes, u_nodes, v_nodes), weight)
            #np.add.at(adjacency_matrix, (b_nodes, v_nodes, u_nodes), weight)

        if len(b_list) > 0:
            b_all = np.concatenate(b_list)
            u_i_all = np.concatenate(u_i_list)
            u_j_all = np.concatenate(u_j_list)
            u_all = np.concatenate(u_list)
            v_all = np.concatenate(v_list)
            w_all = np.concatenate(w_list)

            # pack each adjacency (batch, u_i, u_j, v_id) to unique key
            packed_adjacencies = (
                (b_all * (H * W) + u_i_all * W + u_j_all) * N + v_all
            )

            # sum directional weights per u to v
            unique_keys, inverse_indices = np.unique(packed_adjacencies, return_inverse=True)
            pixel_k_weights = np.zeros(len(unique_keys), dtype=np.float32)
            np.add.at(pixel_k_weights, inverse_indices, w_all)

            # square the total per-pixel neighbor weight (k^2)
            boosted_weights = pixel_k_weights ** exponent

            # extract b, u, v for the unique pixel-color interactions
            first_indices = np.unique(inverse_indices, return_index=True)[1]
            b_unique = b_all[first_indices]
            u_unique = u_all[first_indices]
            v_unique = v_all[first_indices]

            # scatter-add per-pixel squared contributions into adjacency matrix
            np.add.at(adjacency_matrix, (b_unique, u_unique, v_unique), boosted_weights)

        boundaries = sprites.palettes.boundaries  # Shape: (B, N_max)
        denominator = np.minimum(boundaries[:, :, None], boundaries[:, None, :])
        denominator[denominator == 0] = 1.0

        adjacency_matrix /= denominator

        return adjacency_matrix


    def _extract_similarities(self, sprites: SpriteCorpus):
        B = sprites.corpus_size
        N = sprites.max_palette_size

        similarity_matrix = np.zeros((B, N, N), dtype=np.float32)
        if not self.config.color_similarity:
            return similarity_matrix

        valid_nodes = np.arange(N)[None, :] < sprites.palettes.sizes[:, None]  # (B, N_max)
        valid_pairs = valid_nodes[:, :, None] & valid_nodes[:, None, :]  # (B, N_max, N_max)

        labs = sprites.palettes.labmetrics  # (B, N_max,)
        lab1 = np.broadcast_to(labs[:, :, None, :], (B, N, N, 3))[valid_pairs]
        lab2 = np.broadcast_to(labs[:, None, :, :], (B, N, N, 3))[valid_pairs]
        valid_dists = hl.metric.distance(lab1, lab2)  # (m,)

        sims = np.maximum(0.0, 1.0 - (valid_dists / 0.15))
        similarity_matrix[valid_pairs] = sims

        # Trivialize self-similarity (along diagonals)
        idx = np.arange(N)
        similarity_matrix[:, idx, idx] = 0.0

        return similarity_matrix

    
    def _extract_contours(self, sprites: SpriteCorpus):
        B = sprites.corpus_size
        N = sprites.max_palette_size
        id_arrs = sprites.id_arrs  # Shape: (B, H, W)

        contour_matrix = np.zeros((B, N, N), dtype=np.float32)
        if not self.config.contour_continuity:
            return contour_matrix

        outlines_arrs = np.zeros_like(id_arrs, dtype=bool)
        if self.config.contour_continuity:
            for di, dj, _ in lateral_adjacencies[:2]:  # two directions only
                u_id, v_id = batch_slice_in_direction(id_arrs, di, dj)

                # Outline = opaque pixel with transparent neighbor
                t_mask_u = (u_id != -1) & (v_id == -1)
                t_mask_v = (u_id == -1) & (v_id != -1)

                # Assign back to respective positions in img arrays
                assign_shifted_bool(outlines_arrs, t_mask_u, di, dj, is_u=True)
                assign_shifted_bool(outlines_arrs, t_mask_v, di, dj, is_u=False)

        #batch_idx = np.arange(B)[:, None, None]  # Broadcast helper for batch indexing
        for di, dj, _ in weighted_adjacencies:
            u_ids, v_ids = batch_slice_in_direction(id_arrs, di, dj)
            u_outlines, v_outlines = batch_slice_in_direction(outlines_arrs, di, dj)

            valid = (u_ids != -1) & (v_ids != -1) & (u_ids != v_ids)
            if not np.any(valid):
                continue

            # Get batch indices and node IDs for all valid transitions
            # Broadcast batch_idx across H and W slice dimensions
            b_idx, y_idx, x_idx = np.where(valid)
            u_nodes = u_ids[valid]
            v_nodes = v_ids[valid]

            contour_valid = u_outlines[valid] & v_outlines[valid]
            if np.any(contour_valid):
                b_c = b_idx[contour_valid]
                u_c = u_nodes[contour_valid]
                v_c = v_nodes[contour_valid]
                np.add.at(contour_matrix, (b_c, u_c, v_c), 16.0)
                np.add.at(contour_matrix, (b_c, v_c, u_c), 16.0)
                #np.add.at(contour_matrix, (b_nodes[contour_valid], u_nodes[contour_valid], v_nodes[contour_valid]), 16.0)
                #np.add.at(contour_matrix, (b_nodes[contour_valid], v_nodes[contour_valid], u_nodes[contour_valid]), 16.0)

        boundaries = sprites.palettes.boundaries  # Shape: (B, N_max)
        denominator = np.minimum(boundaries[:, :, None], boundaries[:, None, :])
        denominator[denominator == 0] = 1.0

        contour_matrix /= denominator

        return contour_matrix


    def _extract_valid_edges(self, weights, sims, dissimilar_threshold=0.01):
        """Return minimum edge weights (B,) via Maximum Spanning Tree."""
        B, N, _ = weights.shape
        visited = np.zeros((B, N), dtype=bool)
        visited[:, 0] = True  # start Prim's from node 0

        mst_min_weights = np.full(B, fill_value=np.inf, dtype=np.float32)
        for _ in range(N - 1):
            # similar edges connecting visited nodes to unvisited nodes
            available_edges = visited[:, :, None] & ~visited[:, None, :]
            available_edges &= (sims >= dissimilar_threshold)

            # mask invalid edges with -inf (for MST)
            candidate_weights = np.where(available_edges, weights, -np.inf)

            # find max edge across candidates per batch item
            flat_candidates = candidate_weights.reshape(B, -1)
            max_vals = flat_candidates.max(axis=-1)

            # track smallest edge chosen during MST construction
            active_batch = max_vals > -np.inf
            if not np.any(active_batch):
                break  # no more edges left across any sprite in batch

            mst_min_weights[active_batch] = np.minimum(
                mst_min_weights[active_batch],
                max_vals[active_batch]
            )

            flat_idx = flat_candidates.argmax(axis=-1)
            next_v = flat_idx % N  # Column index is target node v

            # ONLY update visited for batch items that actually found an edge
            b_indices = np.arange(B)[active_batch]
            visited[b_indices, next_v[active_batch]] = True

        # fallback threshold to 0.0 for disjoint graphs or untouched weights
        mst_min_weights[mst_min_weights == np.inf] = 0.0

        return weights >= mst_min_weights[:, None, None]

    # ----
    # Below only for reference
    # ----

    def _extract_and_score_ramps(self):
        """Extract and score raw ramps."""
        ramps = []

        # Sort by L to optimize
        sorted_nodes = sorted(
            self.graph.nodes,
            key=lambda i: self.palette.lchgen[i][0],
            reverse=True
        )
        for start in sorted_nodes:
            stack = [(start, [start])]  # for backtracking
            while stack:
                node, prefix = stack.pop()  # backtrack
                extendable = False  # assume should record
                if len(prefix) < self.config.max_length:
                    for neighbor in self.graph.neighbors(node):
                        if neighbor in prefix:
                            continue
                        new_prefix = prefix + [neighbor]

                        if self._is_valid_ramp(new_prefix):
                            stack.append((neighbor, new_prefix))
                            extendable = True

                if not extendable and len(prefix) >= 2:
                    ramps.append(prefix)

        min_length = min(map(len, ramps))
        scores = [self._score_ramp(ramp, min_length) for ramp in ramps]

        return ramps, scores

    def _is_valid_ramp(self, prefix) -> bool:
        """Check whether neighbor is valid candidate. Ramp validation criteria."""
        node_pairs = list(zip(prefix[:-1], prefix[1:]))
        distances = np.array([self.graph[u][v].get("similarity", 0) for u, v in node_pairs])

        if self.config.meaningfulness and not self._is_meaningful(distances):
            return False  # no maximum because ramp detail should be captured
        if self.config.smoothness and not self._is_smooth(distances):
            return False  # differences between distances
        if self.config.monotonicity and not self._is_monotonic_curvature(node_pairs):
            return False  # pick maximum angle
        if self.config.light_to_dark and not self._is_light_to_dark(node_pairs):
            return False  # must be nonincreasing in lightness
        return True

    def _is_meaningful(self, distances):
        return np.all(self.config.min_step_distance <= distances)

    def _is_smooth(self, distances):
        distance_differences = np.diff(distances)
        return np.all(np.abs(distance_differences) <= self.config.max_step_difference)

    def _is_monotonic_curvature(self, node_pairs):
        lab_deltas = [self.palette.labgen[v] - self.palette.labgen[u] for u, v in node_pairs]
        for v1, v2 in list(zip(lab_deltas[:-1], lab_deltas[1:])):
            norm_v1: float = float(np.linalg.norm(v1))
            norm_v2: float = float(np.linalg.norm(v2))
            if norm_v1 == 0.0 or norm_v2 == 0.0:
                continue

            cos_angle = np.dot(v1, v2) / (norm_v1 * norm_v2)
            angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
            angle_deg = np.degrees(angle)

            if angle_deg > self.config.max_step_angle:
                return False
        return True

    def _is_light_to_dark(self, node_pairs):
        """Ensures lightness L* is non-increasing across all steps."""
        for u, v in node_pairs:
            delta_l = self.palette.labgen[v][0] - self.palette.labgen[u][0]
            if delta_l > 0:
                return False
        return True

    def _score_ramp(self, ramp, min_length=2):
        node_pairs = list(zip(ramp[:-1], ramp[1:]))
        similarities = np.array([self.graph[u][v].get("similarity", 0) for u, v in node_pairs])
        steps = np.array([
            self._lchgen_delta(self.palette.lchgen[v], self.palette.lchgen[u])
            for u, v in node_pairs
        ])

        # Step size penalty
        threshold = self.config.step_size_penalty_threshold
        sim_penalties = np.array([
            (threshold - sim) / threshold if sim < threshold else 0
            for sim in similarities
        ])
        #sim_penalties = np.array([
        #    (0.1 - sim) * 10 if sim < 0.1 else
        #    (sim / 5 if sim > 50 else 0)
        #    for sim in similarities
        #])
        step_size_penalty = (np.sqrt(np.mean(sim_penalties) ** 2)) if sim_penalties.size > 0 else 0

        # Step consistency penalty
        diff_penalties = np.abs(similarities[:-1] - similarities[1:])
        step_difference_penalty = (np.sqrt(np.mean(diff_penalties ** 2))) if diff_penalties.size > 0 else 0

        # Monotonicity bonus
        l_changes = self._count_inversions(steps[:, 0])
        c_changes = self._count_inversions(steps[:, 1])
        h_changes = self._count_inversions(steps[:, 2])
        monotonicity_bonus = (
            (0 if l_changes > 0 else 1) +
            (0 if c_changes > 4 else 1 / (c_changes + 1)) +
            (0 if h_changes > 2 else 1 / (h_changes + 1))
        )

        # Length bonus
        length_bonus = (len(ramp) - min_length) * self.config.w_length_bonus

        return monotonicity_bonus + length_bonus - step_size_penalty - step_difference_penalty

    def _lchgen_delta(self, u: np.NDArray, v: np.NDArray):
        difference = u - v
        difference[2] = (difference[2] + 180) % 360 - 180
        return difference

    def _count_inversions(self, diffs):
        if len(diffs) < 2:
            return 0

        significant_diffs = diffs[np.abs(diffs) > 0.05]

        if len(significant_diffs) < 2:
            return 0

        # +1 for positive, -1 for negative
        signs = np.sign(significant_diffs)
        # Count how many times the sign changes; diff of +1 to -1 or vice versa is 2
        direction_changes = np.sum(np.abs(np.diff(signs)) == 2)

        return direction_changes

    def _filter_and_cluster_ramps(self):
        """Filter redundant ramps, cluster similar ones, and return the best ones per cluster."""
        scored_ramps = list(zip(self.ramps, self.scores))

        scored_ramps = self._remove_permutations(scored_ramps)
        scored_ramps = self._remove_subsequences(scored_ramps)

        # Edge case
        if len(scored_ramps) == 1:
            primary_ramp = scored_ramps[0][0]
            return scored_ramps, [{
                "primary_ramp": (
                    primary_ramp,
                    np.sum(self.palette.coverages[primary_ramp])
                ),
                "auxiliary_ramps": []
            }]

        # Clustering
        n = len(scored_ramps)
        distance_matrix = np.zeros((n, n))
        # total_pairs = (n * (n - 1)) // 2
        # pair_count = 0

        for i in range(n):
            for j in range(i + 1, n):
                # pair_count += 1
                dist = self._ramp_edit_distance(scored_ramps[i][0], scored_ramps[j][0])
                distance_matrix[i, j] = dist
                distance_matrix[j, i] = dist

        clustering = AgglomerativeClustering(
            metric="precomputed",
            linkage="average",
            distance_threshold=self.config.cluster_distance_threshold,
            n_clusters=None
        )
        clustering.fit(distance_matrix)
        labels = clustering.labels_  # e.g., [0, 1, 1, 0]

        clusters = []
        for label in np.unique(labels):
            # Assign best scoring ramp to primary
            ramp_indices = np.where(labels == label)[0]
            candidate_scores = [scored_ramps[i][1] for i in ramp_indices]
            best_ramp_index = ramp_indices[np.argmax(candidate_scores)]
            assert best_ramp_index % 1 == 0, best_ramp_index

            primary_ramp = scored_ramps[best_ramp_index][0]
            auxiliary_ramps = [
                scored_ramps[i][0]
                for i in ramp_indices
                if i != best_ramp_index
            ]
            clusters.append({
                "primary_ramp": (
                    primary_ramp, np.sum(self.palette.coverages[primary_ramp])
                ),
                "auxiliary_ramps": [
                    (auxiliary_ramp, np.sum(self.palette.coverages[auxiliary_ramp]))
                    for auxiliary_ramp in auxiliary_ramps
                ]
            })

        return scored_ramps, clusters

    def _remove_permutations(self, scored_ramps):
        combinations = {}  # group ramps by their set of colors
        for ramp, score in scored_ramps:
            combo = frozenset(ramp)
            if combo not in combinations:
                combinations[combo] = []
            combinations[combo].append((ramp, score))

        # pick best permutation from each combination
        best_permutations = [
            max(group, key=lambda x: x[1])
            for group in combinations.values()
        ]
        return best_permutations

    def _remove_subsequences(self, scored_ramps):
        # sort by score (descending) and length (descending) for stability
        scored_ramps.sort(
            key=lambda x: (x[1], len(x[0])),
            reverse=True
        )
        nonsubsequences = []
        all_ramps = [r for r, _ in scored_ramps]  # Keep all ramps for checking

        for i, (ramp, score) in enumerate(scored_ramps):
            other_ramps = all_ramps[:i] + all_ramps[i + 1:]  # list of others
            if not self._is_subsequence_of_any(ramp, other_ramps):
                nonsubsequences.append((ramp, score))

        return nonsubsequences

    def _is_subsequence_of_any(self, candidate, others):
        candidate_length = len(candidate)
        reversed_candidate = list(reversed(candidate))

        for other_ramp in others:
            ramp_length = len(other_ramp)
            if ramp_length <= candidate_length:
                continue

            # contiguous check
            for i in range(ramp_length - candidate_length + 1):
                if (other_ramp[i:i + candidate_length] == candidate or
                    other_ramp[i:i + candidate_length] == reversed_candidate):
                    return True

            # noncontiguous check
            if self.config.cull_noncontiguous_subsequences:
                ramp_idx = 0
                for i in other_ramp:
                    if i == candidate[ramp_idx]:
                        ramp_idx += 1
                        if ramp_idx >= candidate_length:
                            return True

                ramp_idx = 0
                for i in other_ramp:
                    if i == reversed_candidate[ramp_idx]:
                        ramp_idx += 1
                        if ramp_idx >= candidate_length:
                            return True

        return False

    def _ramp_edit_distance(self, ramp_a, ramp_b, similarity_threshold=0.05, swap_cost=0.5, insertion_cost=1, substitution_cost=1, permutation_cost=0.0):
        """Return the edit distance between two ramps from the same sprite."""
        colors_a = [self.palette.labmetric[id] for id in ramp_a]
        colors_b = [self.palette.labmetric[id] for id in ramp_b]

        # sanity check: permutations return permutation cost
        if set(ramp_a) == set(ramp_b):
            return permutation_cost

        len_a, len_b = len(ramp_a), len(ramp_b)
        dp = np.zeros((len_a + 1, len_b + 1))

        for i in range(len_a + 1):
            dp[i][0] = i * insertion_cost
        for j in range(len_b + 1):
            dp[0][j] = j * insertion_cost

        for i in range(1, len_a + 1):
            for j in range(1, len_b + 1):
                c1, c2 = colors_a[i - 1], colors_b[j - 1]

                if hl.metric.distance(c1, c2) < similarity_threshold:
                    subst_cost = 0
                else:
                    subst_cost = substitution_cost

                dp[i][j] = np.min([
                    dp[i - 1][j] + insertion_cost,
                    dp[i][j - 1] + insertion_cost,
                    dp[i - 1][j - 1] + subst_cost
                ])

                # handle adjacent swaps (Damerau-Levenshtein)
                if i > 1 and j > 1 and ramp_a[i - 1] == ramp_b[j - 2] and ramp_a[i - 2] == ramp_b[j - 1]:
                    dp[i, j] = min(float(dp[i, j]), float(dp[i - 2, j - 2] + swap_cost))

        return dp[len_a][len_b]