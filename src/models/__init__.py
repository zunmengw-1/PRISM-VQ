"""PRISM-VQ 核心模型统一导出接口。"""
from .config import DataConfig, PRISMVQConfig, Stage1Config, Stage2Config, TrainingConfig
from .primitives import DLinear, GEGLU, RMSNorm, RankMSELoss, ResBlock, RevIN, RotaryPE, softcap_log1p
from .quantizer import VectorQuantizer
from .stage1_spatial import SpatialEncoder, SpatialRepresentationModel, Stage1Output
from .stage2_prism import ModelVariant, PRISMVQModel, Stage2Output, VALID_VARIANTS
from .temporal_moe import DynamicLoadingGenerator, StructureConditionedMoE, TemporalContextEncoder

__all__ = [
    "DataConfig",
    "Stage1Config",
    "Stage2Config",
    "TrainingConfig",
    "PRISMVQConfig",
    "RevIN",
    "RMSNorm",
    "DLinear",
    "RotaryPE",
    "GEGLU",
    "ResBlock",
    "RankMSELoss",
    "softcap_log1p",
    "VectorQuantizer",
    "SpatialEncoder",
    "SpatialRepresentationModel",
    "Stage1Output",
    "DynamicLoadingGenerator",
    "StructureConditionedMoE",
    "TemporalContextEncoder",
    "PRISMVQModel",
    "Stage2Output",
    "ModelVariant",
    "VALID_VARIANTS",
]
