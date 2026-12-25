"""Sprite."""
from dataclasses import dataclass
from functools import cached_property


from sprite_style_diagnostics.spatial_utils import (
    WEIGHTED_ADJACENCIES, FOUR_CONNECTIVITY, EIGHT_CONNECTIVITY, slice_in_direction
)
import sprite_style_diagnostics.visualization_utils as vis


import numpy as np
from scipy import ndimage
from PIL import Image
from helmlab import Helmlab
hl = Helmlab()


class SpriteCorpus:
    """
    Holds all sprite data in contiguous memory for high-speed vectorization.
    
    - srgb_arrs: Image arrays of sprites.
    - names: Names of sprites (e.g., "apple.png").
    - group_ids: Numerical group ids of sprites.
    - corpus_size: # of sprites in corpus.
    - max_is, max_js: Heights and widths of sprites.
    - max_palette_size: Enforced maximum palette size, to facilitate
        vectorization and catch images with oversized palettes.
    - opaque_masks: Boolean arrays denoting the presence of 
        non-transparent pixels in the corresponding sprite.
    - palette_id_arrs: Integer arrays denoting the pixel's palette id,
        or -1 if transparent in the corresponding sprite.
    - palettes: Value holding the singular PaletteCorpus.
    - bloc_id_arrs: Integer arrays denoting the pixel's bloc id,
        or -1 if transparent in the corresponding sprite.
    - blocs: Value holding the singular BlocCorpus.
    """
    @dataclass(frozen=True)
    class PaletteCorpus:
        """
        Holds the palettes of sprites in batch form.
        In a palette, each color is assigned an id.
        """
        sizes: np.ndarray  # (B,). need to keep track of # of colors per palette
        rgbs: np.ndarray  # (B, sizes, 3), uint8 [0-255]
        counts: np.ndarray  # (B, sizes,), uint32 # of pixels per color
        boundaries: np.ndarray  # (B, sizes,), uint8; # of heterogenous adjacencies per color

        @cached_property
        def labgens(self) -> np.ndarray:
            """Return palettes in helmlab-gen space."""
            lab = hl.gen.from_srgb(self.rgbs / 255.0)
            lab.flags.writeable = False
            return lab

        @cached_property
        def lchgens(self) -> np.ndarray:
            """Return palettes in helmlch-gen space."""
            lch = np.copy(self.labgens)
            lch[..., 1] = np.hypot(self.labgens[..., 1], self.labgens[..., 2])
            lch[..., 2] = np.degrees(np.arctan2(self.labgens[..., 2], self.labgens[..., 1])) % 360.0
            lch.flags.writeable = False
            return lch

        @cached_property
        def labmetrics(self) -> np.ndarray:
            """Return palettes in helmlab-metric space."""
            lab = hl.metric.from_srgb(self.rgbs / 255.0)
            lab.flags.writeable = False
            return lab

        @cached_property
        def coverages(self) -> np.ndarray:
            """Each color's proportion of pixels [0-1]."""
            total_counts = np.maximum(np.sum(self.counts, axis=1, keepdims=True), 1)
            coverages = self.counts / total_counts
            coverages.flags.writeable = False
            return coverages

        @cached_property
        def distance_matrix(self) -> np.ndarray:
            """Distance matrix between palette colors."""
            B, N = self.counts.shape

            distances = np.zeros((B, N, N), dtype=np.float32)

            valid_nodes = np.arange(N)[None, :] < self.sizes[:, None]  # (B, N_max)
            valid_pairs = valid_nodes[:, :, None] & valid_nodes[:, None, :]  # (B, N_max, N_max)

            labs = self.labmetrics  # (B, N_max,)
            lab1 = np.broadcast_to(labs[:, :, None, :], (B, N, N, 3))[valid_pairs]
            lab2 = np.broadcast_to(labs[:, None, :, :], (B, N, N, 3))[valid_pairs]
            valid_dists = hl.metric.distance(lab1, lab2)  # (m,)
            distances[valid_pairs] = valid_dists

            # trivialize self-similarity (along diagonals)
            idx = np.arange(N)
            distances[:, idx, idx] = 0.0

            return distances


    @dataclass(frozen=True)
    class BlocCorpus:
        """
        Holds the color-component (bloc) representation of sprites in batch form.
        Blocs are nodes with edgewise connection to other blocs in lateral or diagonal contact.
        """
        palettes: SpriteCorpus.PaletteCorpus  # reference
        id_arrs: np.ndarray  # (B, H, W). index coords to get bloc id
        counts: np.ndarray  # (B,). need to keep track of # of blocs per sprite
        areas: np.ndarray  # (B, counts). # of pixels taken up per bloc
        palette_ids: np.ndarray  # (B, counts,). index bloc id to get palette id of bloc

        @cached_property
        def perimeters(self) -> np.ndarray:
            """The lateral perimeter of blocs."""
            return self.horizontal_perimeters + self.vertical_perimeters

        @cached_property
        def pa_ratio(self) -> np.ndarray:
            """The perimeter : area ratio per bloc, representing relative edge exposure."""
            return self.perimeters / self.areas

        @cached_property
        def horizontal_perimeters(self) -> np.ndarray:
            """The horizontal perimeter of blocs."""
            B, max_blocs = self.areas.shape
            h_perim = np.zeros((B, max_blocs), dtype=np.int32)

            u_slice, v_slice = slice_in_direction(self.id_arrs, 1, 0) # (B, H-1, W)
            diff = u_slice != v_slice

            for b in range(B):
                u_b = u_slice[b]
                v_b = v_slice[b]
                diff_b = diff[b]

                valid_u = diff_b & (u_b != -1)
                valid_v = diff_b & (v_b != -1)

                np.add.at(h_perim[b], u_b[valid_u], 1)
                np.add.at(h_perim[b], v_b[valid_v], 1)

                # canvas boundaries (left and right outer edges)
                left_col = self.id_arrs[b, :, 0]
                right_col = self.id_arrs[b, :, -1]
                np.add.at(h_perim[b], left_col[left_col != -1], 1)
                np.add.at(h_perim[b], right_col[right_col != -1], 1)

            return h_perim

        @cached_property
        def vertical_perimeters(self) -> np.ndarray:
            """The vertical perimeter of blocs."""
            B, max_blocs = self.areas.shape
            v_perim = np.zeros((B, max_blocs), dtype=np.int32)

            u_slice, v_slice = slice_in_direction(self.id_arrs, 1, 0) # (B, H-1, W)
            diff = u_slice != v_slice

            for b in range(B):
                u_b = u_slice[b]
                v_b = v_slice[b]
                diff_b = diff[b]

                valid_u = diff_b & (u_b != -1)
                valid_v = diff_b & (v_b != -1)

                np.add.at(v_perim[b], u_b[valid_u], 1)
                np.add.at(v_perim[b], v_b[valid_v], 1)

                # canvas boundaries (top and bottom outer edges)
                top_row = self.id_arrs[b, 0, :]
                bot_row = self.id_arrs[b, -1, :]
                np.add.at(v_perim[b], top_row[top_row != -1], 1)
                np.add.at(v_perim[b], bot_row[bot_row != -1], 1)

            return v_perim

        @cached_property
        def silhouette_contacts(self) -> np.ndarray:
            """True only if the bloc laterally contacts a transparent pixel."""
            B, max_blocs = self.areas.shape
            contacts = np.zeros((B, max_blocs), dtype=bool)

            for b in range(B):
                id_arr = self.id_arrs[b]
                transparent_mask = (id_arr == -1)

                # Expand background/transparent mask by 1 pixel laterally (4-connectivity)
                struct_4 = np.array([[0,1,0],[1,1,1],[0,1,0]], dtype=bool)
                dilated_bg = ndimage.binary_dilation(transparent_mask, structure=struct_4)

                # Include canvas edges as background contact
                dilated_bg[0, :] = True
                dilated_bg[-1, :] = True
                dilated_bg[:, 0] = True
                dilated_bg[:, -1] = True

                # Blocs present in the dilated background area touch the silhouette
                border_bloc_ids = np.unique(id_arr[dilated_bg & (id_arr != -1)])
                contacts[b, border_bloc_ids] = True

            return contacts

        @cached_property
        def holes(self) -> np.ndarray:
            """# of holes per bloc."""
            B, max_blocs = self.areas.shape
            hole_counts = np.zeros((B, max_blocs), dtype=np.int32)

            for b in range(B):
                id_arr = self.id_arrs[b]
                n_blocs = self.counts[b]
                if n_blocs == 0:
                    continue

                # Label outer background vs internal holes across the full sprite
                bg_mask = id_arr == -1
                bg_labeled, _ = ndimage.label(bg_mask, structure=FOUR_CONNECTIVITY)

                # The label touching (0,0) is outer background; rest are internal holes
                outer_label = bg_labeled[0, 0]
                hole_mask = bg_mask & (bg_labeled != outer_label)

                if not np.any(hole_mask):
                    continue

                hole_components, num_holes = ndimage.label(hole_mask, structure=FOUR_CONNECTIVITY)

                for h in range(1, num_holes + 1):
                    single_hole = (hole_components == h)
                    # Find adjacent bloc surrounding this hole
                    surrounding = ndimage.binary_dilation(single_hole, structure=FOUR_CONNECTIVITY) & ~single_hole
                    adj_blocs = np.unique(id_arr[surrounding & (id_arr != -1)])

                    # Attribute hole count to surrounding bloc(s)
                    hole_counts[b, adj_blocs] += 1

            return hole_counts

        @cached_property
        def erosion_depths(self) -> np.ndarray:
            """# of times outermost pixels (4-contiguity) can be peeled away from the bloc."""
            B, max_blocs = self.areas.shape
            depths = np.zeros((B, max_blocs), dtype=np.int32)

            for b in range(B):
                id_arr = self.id_arrs[b]
                n_blocs = self.counts[b]

                for bloc_id in range(n_blocs):
                    mask = id_arr == bloc_id
                    if not np.any(mask):
                        continue

                    dist = ndimage.distance_transform_cdt(mask, metric='taxicab')
                    depths[b, bloc_id] = dist.max()

            return depths

        @cached_property
        def horizontal_run_lengths(self) -> np.ndarray:
            """Horizontal run-length statistics per bloc."""
            ...

        @cached_property
        def vertical_run_lengths(self) -> np.ndarray:
            """Vertical run-length statistics per bloc."""
            ...

        # Bloc contacts

        @cached_property
        def contact_matrix(self) -> np.ndarray:
            """Shared lateral perimeter between blocs."""
            return self.horizontal_contact_matrix + self.vertical_contact_matrix

        @cached_property
        def horizontal_contact_matrix(self) -> np.ndarray:
            """Shared horizontal perimeter between blocs."""
            B, max_blocs = self.areas.shape
            adj = np.zeros((B, max_blocs, max_blocs), dtype=np.int32)

            u_slice, v_slice = slice_in_direction(self.id_arrs, 0, 1)
            valid = (u_slice != -1) & (v_slice != -1) & (u_slice != v_slice)

            for b in range(B):
                valid_b = valid[b]
                if not np.any(valid_b):
                    continue
                u = u_slice[b][valid_b]
                v = v_slice[b][valid_b]

                np.add.at(adj[b], (u, v), 1)
                np.add.at(adj[b], (v, u), 1)

            return adj

        @cached_property
        def vertical_contact_matrix(self) -> np.ndarray:
            """Shared vertical perimeter between blocs."""
            B, max_blocs = self.areas.shape
            adj = np.zeros((B, max_blocs, max_blocs), dtype=np.int32)

            u_slice, v_slice = slice_in_direction(self.id_arrs, 1, 0)
            valid = (u_slice != -1) & (v_slice != -1) & (u_slice != v_slice)

            for b in range(B):
                valid_b = valid[b]
                if not np.any(valid_b):
                    continue
                u = u_slice[b][valid_b]
                v = v_slice[b][valid_b]

                np.add.at(adj[b], (u, v), 1)
                np.add.at(adj[b], (v, u), 1)

            return adj

        @cached_property
        def mutual_silhouette_contact_matrix(self) -> np.ndarray:
            """True only if both blocs laterally contact transparent pixels."""
            sil = self.silhouette_contacts  # (B, max_blocs)
            has_contact = self.contact_matrix > 0  # (B, max_blocs, max_blocs)

            # outer product of silhouette statuses paired with lateral contact
            mutual_sil = sil[:, :, None] & sil[:, None, :]
            return mutual_sil & has_contact

        @cached_property
        def diagonal_contact_matrix(self) -> np.ndarray:
            """Diagonal contact between blocs."""
            B, max_blocs = self.areas.shape
            diag_adj = np.zeros((B, max_blocs, max_blocs), dtype=np.int32)

            # diagonal directions: top-right (1, 1) and top-left (1, -1)
            for di, dj in [(1, 1), (1, -1)]:
                u_slice, v_slice = slice_in_direction(self.id_arrs, di, dj)
                valid = (u_slice != -1) & (v_slice != -1) & (u_slice != v_slice)

                for b in range(B):
                    valid_b = valid[b]
                    if not np.any(valid_b):
                        continue
                    u = u_slice[b][valid_b]
                    v = v_slice[b][valid_b]

                    np.add.at(diag_adj[b], (u, v), 1)
                    np.add.at(diag_adj[b], (v, u), 1)

            return diag_adj


    def __init__(self, imgs: list[Image.Image], names=None, group_ids=None, max_palette_size: int=32):
        if max_palette_size < 1:
            raise ValueError(f"max_palette_size of {max_palette_size} must be positive.")
        if not imgs:
            raise ValueError("Input sprite list cannot be empty.")

        unique_dims = {img.size for img in imgs}
        if len(unique_dims) > 1:
            raise ValueError(f"""
                All input sprites must have the same H and W until further notice. 
                Found varying dimensions: {unique_dims}""")
        dims = np.array([img.size for img in imgs])
        self.max_is, self.max_js = dims[:, 0], dims[:, 1]
        self.corpus_size = len(imgs)

        # initialize image arrays. Names and groups are optional
        self.srgb_arrs = np.asarray(imgs)  # (B, H, W, C)
        self.names = np.asarray(  # (B,)
            [str(i) for i in range(self.corpus_size)]
            if group_ids is None else names
        )
        self.group_ids = np.asarray(  # (B,)
            np.zeros(self.corpus_size, dtype=np.int32)
            if group_ids is None else group_ids
        )
        self.max_palette_size = max_palette_size
        self.opaque_masks = self.srgb_arrs[:, :, :, 3] > 0  # (B, W, H)

        self._compute_palettes()
        self._compute_blocs()


    def _compute_palettes(self):
        self.palette_id_arrs = np.full_like(self.opaque_masks, -1, dtype=np.int32)
        palette_sizes = []
        rgbs = []
        counts = []
        boundaries = []

        for b in range(self.corpus_size):
            opaque_mask_b = self.opaque_masks[b]
            opaque_pixels_b = self.srgb_arrs[b][opaque_mask_b][:, :3]

            if len(opaque_pixels_b) == 0:  # empty sprite edge case
                palette_sizes.append(0)
                rgbs.append(np.zeros((0, 3), dtype=np.uint8))
                counts.append(np.zeros((0,), dtype=np.uint32))
                boundaries.append(np.zeros((0,), dtype=np.float32))
                continue

            # unique colors in sprite b
            #rgbs_b, ids_b, counts_b = np.unique(
            #    opaque_pixels_b,
            #    axis=0,
            #    return_inverse=True,
            #    return_counts=True,
            #)

            # pack (N, 3) RGB into 1D uint32 array
            rgb_packed = (opaque_pixels_b[:, 0].astype(np.uint32) << 16) | \
                        (opaque_pixels_b[:, 1].astype(np.uint32) << 8) | \
                        opaque_pixels_b[:, 2].astype(np.uint32)

            # 1D np.unique is orders of magnitude faster than 2D axis=0 unique
            packed_unique, ids_b, counts_b = np.unique(
                rgb_packed, return_inverse=True, return_counts=True
            )

            # unpack back to (N, 3) uint8
            rgbs_b = np.column_stack([
                (packed_unique >> 16) & 0xFF,
                (packed_unique >> 8) & 0xFF,
                packed_unique & 0xFF
            ]).astype(np.uint8)

            n_colors = len(counts_b)
            if n_colors > self.max_palette_size:
                raise ValueError(f"""
                    Sprite #{b} has {n_colors} colors, which exceeds the max_palette_size.
                    Remove it from the corpus or increase max_palette_size!""")
            self.palette_id_arrs[b][opaque_mask_b] = ids_b

            # Boundaries
            boundaries_b = np.zeros(n_colors, dtype=np.float32)
            id_arr_b = self.palette_id_arrs[b]

            # shift id_arrs[b] to find adjacent pixel color pairs (u, v)
            # half of the directions
            for di, dj, weight in WEIGHTED_ADJACENCIES[:4]:
                u_slice, v_slice = slice_in_direction(id_arr_b, di, dj)

                # must be opaque and heterogeneous
                valid = (u_slice != -1) & (v_slice != -1) & (u_slice != v_slice)
                if not np.any(valid):
                    continue

                u_nodes = u_slice[valid]
                v_nodes = v_slice[valid]

                # accumulate boundary counts into local palette indices
                np.add.at(boundaries_b, u_nodes, weight)
                np.add.at(boundaries_b, v_nodes, weight)

            palette_sizes.append(n_colors)
            rgbs.append(rgbs_b)
            counts.append(counts_b)
            boundaries.append(boundaries_b)

        # Nothing stops the max palette size from being dynamically determined,
        # but it's useful to prevent high-number palettes from entering the system
        # max_palette_size = max(np.max(counts), 1)
        palette_sizes = np.array(palette_sizes, dtype=np.int32)
        rgbs_padded = np.zeros((self.corpus_size, self.max_palette_size, 3), dtype=np.uint8)
        counts_padded = np.zeros((self.corpus_size, self.max_palette_size), dtype=np.int32)
        boundaries_padded = np.zeros((self.corpus_size, self.max_palette_size), dtype=np.float32)
        for b in range(self.corpus_size):
            n = palette_sizes[b]
            if n > 0:
                rgbs_padded[b, :n] = rgbs[b]
                counts_padded[b, :n] = counts[b]
                boundaries_padded[b, :n] = boundaries[b]

        self.palettes = self.PaletteCorpus(
            sizes=palette_sizes,
            rgbs=rgbs_padded,
            counts=counts_padded,
            boundaries=boundaries_padded
        )

    def _compute_blocs(self, structure=EIGHT_CONNECTIVITY):
        bloc_id_arrs = np.full_like(self.palette_id_arrs, -1, dtype=np.int32)
        bloc_counts = []
        areas = []
        palette_ids = []

        for b in range(self.corpus_size):
            # palette of this batch
            palette_id_arr_b = self.palette_id_arrs[b]

            color_count = self.palettes.sizes[b]
            if color_count == 0:
                bloc_counts.append(0)
                areas.append(np.array([], dtype=np.int32))
                palette_ids.append(np.array([], dtype=np.int32))
                continue

            b_areas = []
            b_palette_ids = []
            bloc_id_counter = 0

            for c_id in range(color_count):
                color_mask = palette_id_arr_b == c_id  # mask for the color
                labeled_mask, c_bloc_count = ndimage.label(color_mask, structure=structure)
                if c_bloc_count == 0:
                    continue

                # fill out bloc id array with all blocs of this color
                valid_pixels = labeled_mask > 0
                bloc_id_arrs[b][valid_pixels] = labeled_mask[valid_pixels] - 1 + bloc_id_counter

                # compute pixel counts (area) for each bloc of this color
                c_bloc_areas = ndimage.sum_labels(
                    valid_pixels, labeled_mask, index=np.arange(1, c_bloc_count + 1)
                ).astype(np.int32)

                b_areas.append(c_bloc_areas)
                b_palette_ids.append(np.full(c_bloc_count, c_id, dtype=np.int32))

                bloc_id_counter += c_bloc_count

            bloc_counts.append(bloc_id_counter)
            areas.append(
                np.concatenate(b_areas)
                if b_areas else np.array([], dtype=np.int32)
            )
            palette_ids.append(
                np.concatenate(b_palette_ids)
                if b_palette_ids else np.array([], dtype=np.int32)
            )

        # pad data to dense fixed-shape 2D/3D NumPy arrays (B, MAX_BLOCS)
        max_blocs = max(np.max(bloc_counts), 1)
        areas_padded = np.zeros((self.corpus_size, max_blocs), dtype=np.int32)
        palette_ids_padded = np.full((self.corpus_size, max_blocs), -1, dtype=np.int32)

        for b in range(self.corpus_size):
            n = bloc_counts[b]
            if n > 0:
                areas_padded[b, :n] = areas[b]
                palette_ids_padded[b, :n] = palette_ids[b]

        self.blocs = self.BlocCorpus(
            palettes=self.palettes,
            id_arrs=bloc_id_arrs,
            counts=bloc_counts,
            areas=areas_padded,
            palette_ids=palette_ids_padded
        )


    def get_pixel(self, corpus_idx: int, i: int, j: int):
        """
        Return an id if there is an opaque pixel
        at the location, or -1 otherwise.
        """
        if i<0 or j<0 or i >= self.max_is[corpus_idx] or j >= self.max_js[corpus_idx]:
            return -1  # out of bounds

        pixel_id = self.palette_id_arrs[corpus_idx, i, j]
        return pixel_id  # srgb or -1 if not opaque


    def display(self, corpus_idx: int, l_only=False):
        """Display an image array in color or grayscale (L channel)."""
        if l_only:
            id_arr = self.palette_id_arrs[corpus_idx]
            valid_mask = id_arr != -1

            labgen_arr = np.full((*id_arr.shape, 3), [1, 0, 0], dtype=np.float32)
            labgen_arr[valid_mask] = self.palettes.labgens[corpus_idx][id_arr[valid_mask]]
            labgen_arr[:, :, 1:] = 0
            arr = hl.gen.to_srgb(labgen_arr)
        else:
            arr = self.srgb_arrs[corpus_idx]

        vis.print_image(arr)


    def display_by_name(self, name: str, l_only=False):
        """Display an image array in color or grayscale (L channel)."""
        condition = self.names == name
        idx = np.argmax(condition) if np.any(condition) else -1

        if idx == -1:
            print(f"{name} not found")
            return
        print(f"idx: {idx}")
        self.display(idx, l_only)


class UnusedSprite:
    """Do not use. Freezes a pixel art .png and extracts information, including palette."""
    @dataclass(frozen=True, slots=True)
    class Palette:
        """Palette without image information. Each color has an id used for access."""
        #__slots__ = ('__dict__',)

        rgb: np.ndarray  # (N, 3), uint8 [0-255]
        counts: np.ndarray  # (N,), # of pixels per color
        boundaries: np.ndarray  # (N,), uint8; # of heterogenous adjacencies per color

        @cached_property
        def labgen(self) -> np.ndarray:
            """Calculate palette in helmlab-gen space on demand."""
            lab = hl.gen.from_srgb(self.rgb / 255.0)
            lab.flags.writeable = False
            return lab

        @cached_property
        def lchgen(self) -> np.ndarray:
            """Calculate palette in helmlch-gen space on demand."""
            lch = np.copy(self.labgen)
            lch[..., 1] = np.hypot(self.labgen[..., 1], self.labgen[..., 2])
            lch[..., 2] = np.degrees(np.arctan2(self.labgen[..., 2], self.labgen[..., 1])) % 360.0
            lch.flags.writeable = False
            return lch

        @cached_property
        def labmetric(self) -> np.ndarray:
            """Calculate palette in helmlab-metric space on demand."""
            lab = hl.metric.from_srgb(self.rgb / 255.0)
            lab.flags.writeable = False
            return lab

        @cached_property
        def coverages(self) -> np.ndarray:
            """Each color's proportion of pixels [0-1]."""
            coverages = self.counts / np.sum(self.counts)
            coverages.flags.writeable = False
            return coverages

    def __init__(self, img):
        self.srgb_arr = np.asarray(img)
        self.max_i, self.max_j, _ = self.srgb_arr.shape

        self.opaque_mask = self.srgb_arr[:, :, 3] != 0
        self.opaque_coords = np.where(self.opaque_mask)

        self._compute_palette()

    def _compute_palette(self):
        opaque_pixels = self.srgb_arr[self.opaque_mask][:, :3].reshape(-1, 3)
        rgb, ids, counts = np.unique(
            opaque_pixels,
            axis=0,
            return_inverse=True,
            return_counts=True,
        )

        self.id_arr = np.full_like(self.srgb_arr, -1, dtype=np.int32)
        self.id_arr[self.opaque_mask] = ids

        boundaries = np.zeros(len(counts))
        for i, j in self.opaque_coords:
            u = self.get_pixel(i, j)
            for di, dj, weight in WEIGHTED_ADJACENCIES[0:4]:
                v = self.get_pixel(i+di, j+dj)
                if v == -1 or u == v:
                    continue
                boundaries[u] += weight
                boundaries[v] += weight

        self.palette = self.Palette(
            rgb=rgb,
            counts=counts,
            boundaries=boundaries
        )

    def get_pixel(self, i, j):
        """
        Return an id if there is an opaque pixel
        at the location, or -1 otherwise.
        """
        if i<0 or j<0 or i >= self.max_i or j >= self.max_j:
            return -1  # out of bounds

        pixel_id = self.id_arr[i, j]
        return pixel_id  # srgb or -1 if not opaque

    def display(self, l_only=False):
        """Display image array in color or grayscale (L channel)."""
        if l_only:
            labgen_arr = self.palette.labgen[self.id_arr].copy()
            labgen_arr[:, :, 1:] = 0
            arr = hl.gen.to_srgb(labgen_arr)
        else:
            arr = self.srgb_arr

        vis.print_image(arr)
