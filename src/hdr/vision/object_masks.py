"""Find an object by name in the first picture of a clip, and follow its outline through the rest.

Grounding DINO turns words ("a tomato soup can") into a box. SAM 2 turns the box into the exact pixels
the object covers, and keeps following them. Neither was trained on our clips.
"""

from functools import cache

import numpy as np
import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2VideoModel, Sam2VideoProcessor

DETECTOR, TRACKER = "IDEA-Research/grounding-dino-tiny", "facebook/sam2.1-hiera-tiny"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
NUMBERS = torch.float16 if DEVICE == "mps" else torch.float32
PICTURES_REMEMBERED = 3  # SAM 2 normally looks back at 7. On our clips 3 gave the same outline, much faster


@cache
def _load():
    tracker = Sam2VideoModel.from_pretrained(TRACKER)
    tracker.num_maskmem = tracker.config.num_maskmem = PICTURES_REMEMBERED
    return (
        AutoProcessor.from_pretrained(DETECTOR),
        AutoModelForZeroShotObjectDetection.from_pretrained(DETECTOR).eval(),
        Sam2VideoProcessor.from_pretrained(TRACKER),
        tracker.to(DEVICE, NUMBERS).eval(),
    )


@torch.inference_mode()
def find_box(image: np.ndarray, name: str) -> tuple[np.ndarray, float]:
    """The box (left, top, right, bottom) that best matches the name, and how sure the detector is."""
    processor, detector, *_ = _load()
    inputs = processor(images=image, text=f"{name}.", return_tensors="pt")
    found = processor.post_process_grounded_object_detection(
        detector(**inputs), inputs.input_ids, threshold=0.2, text_threshold=0.2, target_sizes=[image.shape[:2]]
    )[0]
    if len(found["scores"]) == 0:
        raise ValueError(f"no {name!r} found in the picture")
    best = found["scores"].argmax()
    return found["boxes"][best].numpy(), float(found["scores"][best])


@torch.inference_mode()
def track_masks(images: list[np.ndarray], box: np.ndarray | None = None, outline: np.ndarray | None = None) -> np.ndarray:
    """(frames, height, width) True where the object is visible, given its box or outline in the first picture."""
    *_, processor, tracker = _load()
    session = processor.init_video_session(video=images, inference_device=DEVICE, dtype=NUMBERS)
    shown = {"input_masks": [outline]} if box is None else {"input_boxes": [[[float(x) for x in box]]]}
    processor.add_inputs_to_inference_session(session, frame_idx=0, obj_ids=1, **shown)
    masks = np.zeros((len(images), *images[0].shape[:2]), dtype=bool)
    for output in tracker.propagate_in_video_iterator(session, start_frame_idx=0):
        mask = processor.post_process_masks([output.pred_masks], [images[0].shape[:2]], binarize=True)[0]
        masks[output.frame_idx] = mask.cpu().numpy().reshape(masks.shape[1:])
    return masks


class LiveMask:
    """Like `track_masks`, one picture at a time, for when the next picture does not exist yet."""

    def __init__(self, name: str):
        self.name, self.session = name, None

    @torch.inference_mode()
    def __call__(self, image: np.ndarray) -> np.ndarray:
        *_, processor, tracker = _load()
        inputs = processor(images=image, return_tensors="pt").to(DEVICE)
        if self.session is None:
            box, _ = find_box(image, self.name)
            self.session = processor.init_video_session(inference_device=DEVICE, dtype=NUMBERS)
            processor.add_inputs_to_inference_session(
                self.session,
                frame_idx=0,
                obj_ids=1,
                input_boxes=[[[float(x) for x in box]]],
                original_size=inputs.original_sizes[0],
            )
        output = tracker(inference_session=self.session, frame=inputs.pixel_values[0].to(NUMBERS))
        mask = processor.post_process_masks([output.pred_masks], [image.shape[:2]], binarize=True)[0]
        self._forget(output.frame_idx, tracker.config.max_object_pointers_in_encoder)
        return mask.cpu().numpy().reshape(image.shape[:2])

    def _forget(self, now: int, looks_back: int) -> None:
        """Drop what the tracker will never use again. Otherwise it keeps every picture, 6 MB each."""
        # The tracker numbers new pictures by counting these, so empty the slot but keep it
        self.session.processed_frames[now] = None
        for outputs in self.session.output_dict_per_obj.values():
            recent = outputs["non_cond_frame_outputs"]
            for old in [frame for frame in recent if frame <= now - looks_back]:
                del recent[old]
