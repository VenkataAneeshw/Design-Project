"""
video_processor.py
------------------
Extracts and preprocesses frames from video files for VLM API input.

Supports:
- Uniform frame sampling (default: 8 frames)
- Frame resizing
- Output as PIL Images or base64-encoded JPEG strings
"""

import base64
import io
import logging
import math
from pathlib import Path
from typing import List, Literal, Optional, Tuple, Union

import cv2
from PIL import Image

logger = logging.getLogger(__name__)

OutputFormat = Literal["pil", "base64"]


class VideoProcessor:
    """
    Extracts frames from a video file using OpenCV with uniform temporal sampling.

    Args:
        num_frames:   Number of frames to extract uniformly across the video.
        max_size:     Maximum dimension (width or height) to resize frames to.
                      Preserves aspect ratio. None disables resizing.
        output_format: 'pil' returns PIL.Image objects;
                       'base64' returns JPEG-encoded base64 strings.
        jpeg_quality:  JPEG quality for base64 output (1–95). Higher = better quality.
    """

    def __init__(
        self,
        num_frames: int = 8,
        max_size: Optional[int] = 768,
        output_format: OutputFormat = "base64",
        jpeg_quality: int = 85,
    ):
        if num_frames < 1:
            raise ValueError("num_frames must be >= 1")
        if jpeg_quality < 1 or jpeg_quality > 95:
            raise ValueError("jpeg_quality must be between 1 and 95")

        self.num_frames = num_frames
        self.max_size = max_size
        self.output_format = output_format
        self.jpeg_quality = jpeg_quality

    def extract_frames(
        self, video_path: str
    ) -> List[Union[Image.Image, str]]:
        """
        Extract uniformly sampled frames from a video file.

        Frames are selected at evenly-spaced indices across the full
        duration so temporal coverage is always complete regardless of
        video length or frame rate.

        Args:
            video_path: Absolute or relative path to the video file.

        Returns:
            List of PIL Images or base64 strings, depending on output_format.

        Raises:
            FileNotFoundError: If the video file does not exist.
            RuntimeError: If OpenCV cannot open or read the video.
        """
        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV could not open video: {video_path}")

        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)

            if total_frames <= 0:
                raise RuntimeError(
                    f"Could not determine frame count for: {video_path}"
                )

            logger.debug(
                "Video '%s': %d total frames @ %.2f fps", path.name, total_frames, fps
            )

            # Compute uniformly distributed frame indices
            sample_count = min(self.num_frames, total_frames)
            indices = self._uniform_indices(total_frames, sample_count)

            frames: List[Union[Image.Image, str]] = []
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, bgr_frame = cap.read()
                if not ret:
                    logger.warning(
                        "Failed to read frame %d from '%s'; skipping.", idx, path.name
                    )
                    continue

                # Convert BGR → RGB
                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(rgb_frame)

                if self.max_size:
                    pil_image = self._resize(pil_image, self.max_size)

                if self.output_format == "base64":
                    frames.append(self._to_base64(pil_image))
                else:
                    frames.append(pil_image)

            logger.debug(
                "Extracted %d/%d frames from '%s'",
                len(frames),
                self.num_frames,
                path.name,
            )
            return frames

        finally:
            cap.release()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _uniform_indices(total: int, count: int) -> List[int]:
        """
        Return `count` evenly spaced integer frame indices in [0, total-1].
        Uses half-open intervals so first and last frames are included.
        """
        if count == 1:
            return [total // 2]
        step = (total - 1) / (count - 1)
        return [round(i * step) for i in range(count)]

    @staticmethod
    def _resize(image: Image.Image, max_size: int) -> Image.Image:
        """
        Resize image so its largest dimension equals max_size.
        Does nothing if the image is already smaller.
        """
        w, h = image.size
        if max(w, h) <= max_size:
            return image
        scale = max_size / max(w, h)
        new_w = math.floor(w * scale)
        new_h = math.floor(h * scale)
        return image.resize((new_w, new_h), Image.LANCZOS)

    def _to_base64(self, image: Image.Image) -> str:
        """Encode a PIL Image as a base64 JPEG string."""
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=self.jpeg_quality)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    def __repr__(self) -> str:
        return (
            f"VideoProcessor("
            f"num_frames={self.num_frames}, "
            f"max_size={self.max_size}, "
            f"output_format={self.output_format!r})"
        )
