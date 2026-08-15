"""File utils."""
import os
import random
from pathlib import Path
from PIL import Image


def find_project_root(anchor_name="dataset") -> Path:
    """Climbs up directories until it finds the folder containing the anchor."""
    current_path = Path.cwd().resolve()
    for parent in [current_path] + list(current_path.parents):
        if (parent / anchor_name).exists():
            return parent
    # Fallback to current working directory if not found
    return current_path

PROJECT_ROOT = find_project_root()


def get_item_directory(namespace):
    """Return path to /items/ directory of the namespace."""
    return PROJECT_ROOT / "dataset" / namespace / "items"


def get_image(namespace, fname):
    """
    Return image from path.
    """
    folder = get_item_directory(namespace)
    file_path = os.path.join(folder, fname)
    img = load_texture(file_path)

    if not img:
        print("Image not found.")
        exit(1)

    return img


def get_all_images(namespace):
    """
    Return all images from a namespace.
    """
    imgs = []
    fnames = []

    folder = get_item_directory(namespace)
    for fname in sorted(f for f in os.listdir(folder) if f.endswith(".png")):
        file_path = os.path.join(folder, fname)
        imgs.append(load_texture(file_path))
        fnames.append(fname)

    return imgs, fnames


def get_random_image(namespace):
    """
    Get random image from a namespace.
    """
    imgs = []

    folder = get_item_directory(namespace)
    for fname in sorted(f for f in os.listdir(folder) if f.endswith(".png")):
        file_path = os.path.join(folder, fname)
        imgs.append(load_texture(file_path))

    return random.choice(imgs)


def load_texture(path):
    """Loads a texture as-is from the path (textures should natively be RGBA)."""
    return Image.open(path).convert("RGBA")
