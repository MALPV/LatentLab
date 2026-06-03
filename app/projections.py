import numpy as np
from sklearn.decomposition import PCA
from typing import List

class LatentProjector:
    """
    Handles dimensionality reduction of high-dimensional LLM hidden states
    into 2D and 3D coordinates for trajectory mapping.
    """
    def __init__(self, hidden_states: List[np.ndarray]):
        self.raw_data = np.array(hidden_states)
        self.n_samples, self.n_features = self.raw_data.shape

    def project_2d(self) -> np.ndarray:
        """
        Projects activations into 2D coordinates.
        Returns shape (n_samples, 2), falling back safely on short generations.
        """
        if self.n_samples < 2:
            return np.zeros((self.n_samples, 2))
        
        n_comp = min(2, self.n_samples, self.n_features)
        pca = PCA(n_components=n_comp)
        reduced = pca.fit_transform(self.raw_data)
        
        if reduced.shape[1] < 2:
            padding = np.zeros((self.n_samples, 2 - reduced.shape[1]))
            reduced = np.hstack((reduced, padding))
            
        return reduced

    def project_3d(self) -> np.ndarray:
        """
        Projects activations into 3D coordinates.
        Returns shape (n_samples, 3), falling back safely on short generations.
        """
        if self.n_samples < 3:
            fallback = np.zeros((self.n_samples, 3))
            if self.n_samples >= 1:
                proj_2d = self.project_2d()
                fallback[:, :2] = proj_2d
            return fallback
            
        n_comp = min(3, self.n_samples, self.n_features)
        pca = PCA(n_components=n_comp)
        reduced = pca.fit_transform(self.raw_data)
        
        if reduced.shape[1] < 3:
            padding = np.zeros((self.n_samples, 3 - reduced.shape[1]))
            reduced = np.hstack((reduced, padding))
            
        return reduced
