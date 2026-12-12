from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class PredictRequest(_message.Message):
    __slots__ = ("image", "include_heatmap", "detect_leaves")
    IMAGE_FIELD_NUMBER: _ClassVar[int]
    INCLUDE_HEATMAP_FIELD_NUMBER: _ClassVar[int]
    DETECT_LEAVES_FIELD_NUMBER: _ClassVar[int]
    image: bytes
    include_heatmap: bool
    detect_leaves: bool
    def __init__(self, image: _Optional[bytes] = ..., include_heatmap: _Optional[bool] = ..., detect_leaves: _Optional[bool] = ...) -> None: ...

class LabelScore(_message.Message):
    __slots__ = ("label", "score")
    LABEL_FIELD_NUMBER: _ClassVar[int]
    SCORE_FIELD_NUMBER: _ClassVar[int]
    label: str
    score: float
    def __init__(self, label: _Optional[str] = ..., score: _Optional[float] = ...) -> None: ...

class LeafResult(_message.Message):
    __slots__ = ("x0", "y0", "x1", "y1", "detector_score", "label", "confidence", "top_k", "is_ood", "also_present")
    X0_FIELD_NUMBER: _ClassVar[int]
    Y0_FIELD_NUMBER: _ClassVar[int]
    X1_FIELD_NUMBER: _ClassVar[int]
    Y1_FIELD_NUMBER: _ClassVar[int]
    DETECTOR_SCORE_FIELD_NUMBER: _ClassVar[int]
    LABEL_FIELD_NUMBER: _ClassVar[int]
    CONFIDENCE_FIELD_NUMBER: _ClassVar[int]
    TOP_K_FIELD_NUMBER: _ClassVar[int]
    IS_OOD_FIELD_NUMBER: _ClassVar[int]
    ALSO_PRESENT_FIELD_NUMBER: _ClassVar[int]
    x0: int
    y0: int
    x1: int
    y1: int
    detector_score: float
    label: str
    confidence: float
    top_k: _containers.RepeatedCompositeFieldContainer[LabelScore]
    is_ood: bool
    also_present: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, x0: _Optional[int] = ..., y0: _Optional[int] = ..., x1: _Optional[int] = ..., y1: _Optional[int] = ..., detector_score: _Optional[float] = ..., label: _Optional[str] = ..., confidence: _Optional[float] = ..., top_k: _Optional[_Iterable[_Union[LabelScore, _Mapping]]] = ..., is_ood: _Optional[bool] = ..., also_present: _Optional[_Iterable[str]] = ...) -> None: ...

class PredictResponse(_message.Message):
    __slots__ = ("label", "confidence", "top_k", "is_ood", "heatmap_png", "model_version", "leaves", "image_width", "image_height", "also_present")
    LABEL_FIELD_NUMBER: _ClassVar[int]
    CONFIDENCE_FIELD_NUMBER: _ClassVar[int]
    TOP_K_FIELD_NUMBER: _ClassVar[int]
    IS_OOD_FIELD_NUMBER: _ClassVar[int]
    HEATMAP_PNG_FIELD_NUMBER: _ClassVar[int]
    MODEL_VERSION_FIELD_NUMBER: _ClassVar[int]
    LEAVES_FIELD_NUMBER: _ClassVar[int]
    IMAGE_WIDTH_FIELD_NUMBER: _ClassVar[int]
    IMAGE_HEIGHT_FIELD_NUMBER: _ClassVar[int]
    ALSO_PRESENT_FIELD_NUMBER: _ClassVar[int]
    label: str
    confidence: float
    top_k: _containers.RepeatedCompositeFieldContainer[LabelScore]
    is_ood: bool
    heatmap_png: bytes
    model_version: str
    leaves: _containers.RepeatedCompositeFieldContainer[LeafResult]
    image_width: int
    image_height: int
    also_present: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, label: _Optional[str] = ..., confidence: _Optional[float] = ..., top_k: _Optional[_Iterable[_Union[LabelScore, _Mapping]]] = ..., is_ood: _Optional[bool] = ..., heatmap_png: _Optional[bytes] = ..., model_version: _Optional[str] = ..., leaves: _Optional[_Iterable[_Union[LeafResult, _Mapping]]] = ..., image_width: _Optional[int] = ..., image_height: _Optional[int] = ..., also_present: _Optional[_Iterable[str]] = ...) -> None: ...

class HealthRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class HealthResponse(_message.Message):
    __slots__ = ("status", "model_version")
    STATUS_FIELD_NUMBER: _ClassVar[int]
    MODEL_VERSION_FIELD_NUMBER: _ClassVar[int]
    status: str
    model_version: str
    def __init__(self, status: _Optional[str] = ..., model_version: _Optional[str] = ...) -> None: ...
