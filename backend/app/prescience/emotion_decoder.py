"""Small-sample linear probes for frozen stimulus representations."""

from dataclasses import dataclass

import numpy as np

from .state_engine import EMOTIONS


@dataclass(frozen=True)
class EmotionDecoder:
    """A class-balanced ridge probe with development-only feature scaling."""

    centers: tuple[np.ndarray, ...]
    scales: tuple[float, ...]
    feature_center: np.ndarray
    label_center: np.ndarray
    coefficients: np.ndarray

    @classmethod
    def fit(cls, blocks: tuple[np.ndarray, ...], labels: list[str], *, penalty: float = 1.0) -> "EmotionDecoder":
        if (not blocks or not labels or penalty <= 0 or not np.isfinite(penalty)
                or set(labels) != set(EMOTIONS)):
            raise ValueError("The development set needs all seven labels and a positive ridge penalty")
        if any(x.ndim != 2 or x.shape[0] != len(labels) or not x.shape[1] or not np.isfinite(x).all() for x in blocks):
            raise ValueError("Each development feature block needs one finite row per label")
        targets = np.eye(len(EMOTIONS))[[EMOTIONS.index(label) for label in labels]]
        counts = targets.sum(axis=0)
        weights = (targets / counts).sum(axis=1) / len(EMOTIONS)
        centers = tuple(np.average(block, axis=0, weights=weights) for block in blocks)
        centered = [block - center for block, center in zip(blocks, centers, strict=True)]
        scales = tuple(float(np.sqrt(np.average(np.sum(block ** 2, axis=1), weights=weights))) or 1.0 for block in centered)
        features = np.column_stack([block / scale for block, scale in zip(centered, scales, strict=True)]) / np.sqrt(len(blocks))
        feature_center = np.average(features, axis=0, weights=weights)
        label_center = np.average(targets, axis=0, weights=weights)
        roots = np.sqrt(weights)[:, None]
        design = roots * (features - feature_center)
        response = roots * (targets - label_center)
        # Solve in the number of clips rather than the number of cortical vertices.
        dual = np.linalg.solve(design @ design.T + penalty * np.eye(len(labels)), response)
        return cls(centers, scales, feature_center, label_center, design.T @ dual)

    def scores(self, blocks: tuple[np.ndarray, ...]) -> np.ndarray:
        if len(blocks) != len(self.centers) or any(
            block.ndim != 2 or block.shape[1:] != center.shape or not np.isfinite(block).all()
            for block, center in zip(blocks, self.centers, strict=True)
        ):
            raise ValueError("Inference blocks must use the frozen development feature layout")
        scaled = [(block - center) / scale for block, center, scale in zip(blocks, self.centers, self.scales, strict=True)]
        features = np.column_stack(scaled) / np.sqrt(len(blocks))
        return (features - self.feature_center) @ self.coefficients + self.label_center
