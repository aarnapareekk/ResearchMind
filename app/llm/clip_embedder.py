import os
import torch
import numpy as np
from PIL import Image

try:
    import clip
except ImportError as e:
    raise ImportError(
        "CLIP is not installed.\n"
        "Run:\n"
        "pip install git+https://github.com/openai/CLIP.git\n"
        "pip install torch torchvision Pillow"
    ) from e


class CLIPEmbedder:
    """
    Generate CLIP embeddings for:
    - images (for figure storage)
    - text queries (for figure retrieval)

    WHY CLIP:
    - CLIP image encoder and text encoder output vectors in the SAME space
    - This enables true cross-modal retrieval:
        query text -> find relevant images directly
    - Unlike the old approach, retrieval does not depend only on
      Gemini-generated figure descriptions
    """

    def __init__(self, model_name: str = "ViT-B/32"):
        print(f"[..] Loading CLIP model: {model_name}")

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.preprocess = clip.load(
            model_name,
            device=self.device
        )
        self.model.eval()
        self.dimension = 512

        print(
            f"[OK] CLIP ready | model={model_name} | "
            f"device={self.device} | dim={self.dimension}"
        )

    def _normalize(self, features: torch.Tensor) -> torch.Tensor:
        """
        L2-normalize embeddings.

        WHY:
        - Pinecone uses cosine similarity
        - CLIP retrieval works best with normalized vectors
        """
        return features / features.norm(dim=-1, keepdim=True)

    def embed_text(self, text: str) -> np.ndarray:
        """
        Embed a single text query using CLIP text encoder.

        Returns:
            numpy array of shape (512,)
        """
        if not text or not text.strip():
            raise ValueError("Cannot embed empty text with CLIP")

        tokens = clip.tokenize([text], truncate=True).to(self.device)

        with torch.no_grad():
            features = self.model.encode_text(tokens)
            features = self._normalize(features)

        return features.cpu().numpy()[0]

    def embed_image(self, image_path: str) -> np.ndarray:
        """
        Embed a single image using CLIP image encoder.

        Returns:
            numpy array of shape (512,)
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        image = Image.open(image_path).convert("RGB")
        tensor = self.preprocess(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            features = self.model.encode_image(tensor)
            features = self._normalize(features)

        return features.cpu().numpy()[0]

    def embed_images_batch(
        self,
        image_paths: list[str],
        batch_size: int = 16
    ) -> tuple[np.ndarray, list[int]]:
        """
        Embed multiple images in batches.

        Returns:
            (
                embeddings: np.ndarray of shape (N, 512),
                failed_indices: list[int]
            )

        WHY failed_indices:
        - lets caller skip bad images cleanly
        - ingestion continues even if one image is corrupted
        """
        all_batches = []
        failed_indices = []

        for start in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[start:start + batch_size]
            tensors = []

            for local_i, path in enumerate(batch_paths):
                global_i = start + local_i
                try:
                    image = Image.open(path).convert("RGB")
                    tensors.append(self.preprocess(image))
                except Exception as e:
                    print(f"   [WARN] Could not load image: {path} | {e}")
                    failed_indices.append(global_i)

                    # keep positional alignment with zero placeholder
                    tensors.append(torch.zeros(3, 224, 224))

            if not tensors:
                continue

            batch_tensor = torch.stack(tensors).to(self.device)

            with torch.no_grad():
                features = self.model.encode_image(batch_tensor)
                features = self._normalize(features)

            all_batches.append(features.cpu().numpy())

        if not all_batches:
            return np.zeros((len(image_paths), self.dimension)), list(range(len(image_paths)))

        embeddings = np.vstack(all_batches)
        return embeddings, failed_indices