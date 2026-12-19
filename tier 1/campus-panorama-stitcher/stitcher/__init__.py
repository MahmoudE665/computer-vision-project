"""N-image landmark & campus panorama stitcher.

Pipeline: binary features (AKAZE / ORB) -> ratio-test matching -> RANSAC
homographies -> automatic ordering graph (maximum spanning tree) -> inverse
warping onto a shared canvas -> feather or multi-band blending.
"""

from stitcher.features import FeatureSet, PairMatch, detect_features, match_pair
from stitcher.graph_order import PanoramaLayout, build_layout
from stitcher.blender import blend_feather, blend_multiband, warp_all
from stitcher.pipeline import StitchConfig, StitchResult, stitch_images

__all__ = [
    "FeatureSet",
    "PairMatch",
    "detect_features",
    "match_pair",
    "PanoramaLayout",
    "build_layout",
    "blend_feather",
    "blend_multiband",
    "warp_all",
    "StitchConfig",
    "StitchResult",
    "stitch_images",
]

__version__ = "1.0.0"
