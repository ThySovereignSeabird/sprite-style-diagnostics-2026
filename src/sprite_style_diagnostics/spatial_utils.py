"""Spatial utils."""
import numpy as np

def slice_in_direction(id_arr: np.ndarray, di: int, dj: int):
    """Return u_slice & v_slice which together represent adjacencies from pixel u to pixel v."""
    u_slice, v_slice = id_arr, id_arr
    if di == 1:
        u_slice = u_slice[:-1, :]
        v_slice = v_slice[1:, :]
    elif di == -1:
        u_slice = u_slice[1:, :]
        v_slice = v_slice[:-1, :]
    if dj == 1:
        u_slice = u_slice[:, :-1]
        v_slice = v_slice[:, 1:]
    elif dj == -1:
        u_slice = u_slice[:, 1:]
        v_slice = v_slice[:, :-1]

    return u_slice, v_slice

def batch_slice_in_direction(id_arr: np.ndarray, di: int, dj: int):
    """BATCH: Return u_slice & v_slice which together represent adjacencies from pixel u to pixel v."""
    u_slice, v_slice = id_arr, id_arr
    if di == 1:
        u_slice = u_slice[:, :-1, :]
        v_slice = v_slice[:, 1:, :]
    elif di == -1:
        u_slice = u_slice[:, 1:, :]
        v_slice = v_slice[:, :-1, :]
    if dj == 1:
        u_slice = u_slice[:, :, :-1]
        v_slice = v_slice[:, :, 1:]
    elif dj == -1:
        u_slice = u_slice[:, :, 1:]
        v_slice = v_slice[:, :, :-1]

    return u_slice, v_slice

def assign_shifted_bool(target: np.ndarray, mask: np.ndarray, di: int, dj: int, is_u: bool):
    """Assign boolean mask results back into 3D grid target (B, H, W)."""
    if di == 1:
        r_u, r_v = slice(None, -1), slice(1, None)
    elif di == -1:
        r_u, r_v = slice(1, None), slice(None, -1)
    else:
        r_u, r_v = slice(None), slice(None)

    # 2. Determine col slices based on dj
    if dj == 1:
        c_u, c_v = slice(None, -1), slice(1, None)
    elif dj == -1:
        c_u, c_v = slice(1, None), slice(None, -1)
    else:
        c_u, c_v = slice(None), slice(None)
    return

    if is_u:
        target[:, r_u, c_u] |= mask
    else:
        target[:, r_v, c_v] |= mask

    if is_u:
        r_u = slice(None, -1) if di == 1 else (slice(1, None) if di == -1 else slice(None))
        c_u = slice(None, -1) if dj == 1 else (slice(1, None) if dj == -1 else slice(None))
        target[:, r_u, c_u] |= mask
    else:
        r_v = slice(1, None) if di == 1 else (slice(None, -1) if di == -1 else slice(None))
        c_v = slice(1, None) if dj == 1 else (slice(None, -1) if dj == -1 else slice(None))
        target[:, r_v, c_v] |= mask
    
    r_u = slice(None, -1) if di == 1 else (slice(1, None) if di == -1 else slice(None))
    r_v = slice(1, None) if di == 1 else (slice(None, -1) if di == -1 else slice(None))

    c_u = slice(None, -1) if dj == 1 else (slice(1, None) if dj == -1 else slice(None))
    c_v = slice(1, None) if dj == 1 else (slice(None, -1) if dj == -1 else slice(None))

    if is_u:
        target[:, r_u, c_u] |= mask
    else:
        target[:, r_v, c_v] |= mask
