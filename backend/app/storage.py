"""File storage for uploaded images (local disk / Docker volume)."""
import uuid
from io import BytesIO
from pathlib import Path

from PIL import Image as PILImage
from PIL import ImageOps

from .config import get_settings

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
THUMB_SIZE = 320


class InvalidImage(ValueError):
    pass


def save_image(project_id: int, filename: str, data: bytes) -> tuple[str, int, int]:
    """Validate and store an uploaded image. Returns (relative path, width, height).

    EXIF orientation is applied so that what the user sees is what the model sees and what
    is exported - otherwise rotated phone photos produce shifted annotations.
    """
    settings = get_settings()
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise InvalidImage(f"Unsupported file type: {ext or 'none'}")
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise InvalidImage(f"File larger than {settings.max_upload_mb} MB")
    try:
        img = PILImage.open(BytesIO(data))
        img.load()
    except Exception as exc:  # noqa: BLE001 - any decoding error means invalid input
        raise InvalidImage(f"Cannot read image: {exc}") from exc

    transposed = ImageOps.exif_transpose(img)
    rgb = transposed.convert("RGB")
    rel_dir = Path(str(project_id))
    (settings.images_dir / rel_dir).mkdir(parents=True, exist_ok=True)
    stem = uuid.uuid4().hex
    out_ext = ".png" if ext in {".png", ".bmp", ".tif", ".tiff"} else ".jpg"
    rel_path = rel_dir / f"{stem}{out_ext}"
    if transposed is img and ext in {".jpg", ".jpeg", ".png"} and img.mode in ("RGB", "L"):
        (settings.images_dir / rel_path).write_bytes(data)  # keep original bytes, no re-encoding
    elif out_ext == ".png":
        rgb.save(settings.images_dir / rel_path, format="PNG")
    else:
        rgb.save(settings.images_dir / rel_path, format="JPEG", quality=95)

    thumb = rgb.copy()
    thumb.thumbnail((THUMB_SIZE, THUMB_SIZE))
    thumb.save(settings.images_dir / rel_dir / f"{stem}_thumb.jpg", format="JPEG", quality=85)
    return str(rel_path), rgb.width, rgb.height


def image_abspath(rel_path: str) -> Path:
    return get_settings().images_dir / rel_path


def thumb_abspath(rel_path: str) -> Path:
    p = Path(rel_path)
    return get_settings().images_dir / p.parent / f"{p.stem}_thumb.jpg"


def load_rgb(rel_path: str) -> PILImage.Image:
    return PILImage.open(image_abspath(rel_path)).convert("RGB")


def delete_image_files(rel_path: str) -> None:
    for p in (image_abspath(rel_path), thumb_abspath(rel_path)):
        p.unlink(missing_ok=True)
