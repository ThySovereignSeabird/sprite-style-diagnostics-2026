"""Sprite."""
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from PIL import Image
from helmlab import Helmlab
hl = Helmlab()

from sprite_style_diagnostics.constants import weighted_adjacencies
from sprite_style_diagnostics.spatial_utils import slice_in_direction
import sprite_style_diagnostics.visualization_utils as vis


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
    - id_arrs: Integer arrays denoting the pixel's palette id,
        or -1 if transparent in the corresponding sprite.
    - palettes: Value holding the singular PaletteCorpus.
    """
    @dataclass(frozen=True)
    class PaletteCorpus:
        """
        Holds the palettes of sprites in batch form.
        In a palette, each color is assigned an id.
        """
        sizes: np.ndarray  # (B,). need to keep track of # of colors per palette
        rgbs: np.ndarray  # (B, N, 3), uint8 [0-255]
        counts: np.ndarray  # (B, N,), uint32 # of pixels per color
        boundaries: np.ndarray  # (B, N,), uint8; # of heterogenous adjacencies per color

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


    def __init__(self, imgs: list[Image.Image], names=None, group_idxs=None, max_palette_size: int=32):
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
        self.names = (  # (B,)
            np.array([str(i) for i in range(self.corpus_size)])
            if group_idxs is None else names
        )
        self.group_ids = (  # (B,)
            np.zeros(self.corpus_size, dtype=np.int32)
            if group_idxs is None else group_idxs
        )
        self.max_palette_size = max_palette_size

        self.opaque_masks = self.srgb_arrs[:, :, :, 3] != 0  # (B, W, H)
        self._compute_palettes()


    def _compute_palettes(self):
        self.id_arrs = np.full_like(self.opaque_masks, -1, dtype=np.int32)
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
            self.id_arrs[b][opaque_mask_b] = ids_b

            # Boundaries
            boundaries_b = np.zeros(n_colors, dtype=np.float32)
            id_arr_b = self.id_arrs[b]

            # shift id_arrs[b] to find adjacent pixel color pairs (u, v)
            # half of the directions
            for di, dj, weight in weighted_adjacencies[:4]:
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


    def get_pixel(self, corpus_idx: int, i: int, j: int):
        """
        Return an id if there is an opaque pixel
        at the location, or -1 otherwise.
        """
        if i<0 or j<0 or i >= self.max_is[corpus_idx] or j >= self.max_js[corpus_idx]:
            return -1  # out of bounds

        pixel_id = self.id_arrs[corpus_idx, i, j]
        return pixel_id  # srgb or -1 if not opaque


    def display(self, corpus_idx: int, l_only=False):
        """Display an image array in color or grayscale (L channel)."""
        if l_only:
            id_arr = self.id_arrs[corpus_idx]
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
            print(f"{str} not found")
            return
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
            for di, dj, weight in weighted_adjacencies[0:4]:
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
