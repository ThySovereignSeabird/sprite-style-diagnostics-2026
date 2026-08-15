"""Sprite."""
from dataclasses import dataclass
from functools import cached_property
import sprite_style_diagnostics.visualization_utils as vis
from sprite_style_diagnostics.constants import weighted_adjacencies

import numpy as np
from helmlab import Helmlab
hl = Helmlab()

class SpriteCorpus:
    """Holds all image arrays in contiguous memory for high-speed vectorization."""
    def __init__(self, srgb_batch: np.ndarray, id_batch: np.ndarray, palette_batch: np.ndarray):
        self.srgb = srgb_batch  # (B, H, W, 4)
        self.ids = id_batch  # Shape: (B, H, W)
        self.palettes = palette_batch  # Shape: (B, N_max, 3)

    def compute_all_spatial_adjacencies(self) -> np.ndarray:
        """Runs vectorized matrix ops across all sprites at once."""
        center = self.ids[:, :, :-1]
        right  = self.ids[:, :, 1:]
        
        valid = (center != -1) & (right != -1) & (center != right)
        return adj_matrices

class Sprite:
    """Freezes a pixel art .png and extracts information, including palette."""
    @dataclass(frozen=True, slots=True)
    class Palette:
        """Palette without image information. Each color has an id used for access."""
        __slots__ = ('__dict__',)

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
