"""
Favorites Manager: Save and organize latent space discoveries.

Allows saving:
- Latent vectors (z positions)
- Generated audio files
- Metadata (timestamps, model used, notes)
"""

import json
import hashlib
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import Optional, Dict, List, Tuple

import torch
import numpy as np
import soundfile as sf


@dataclass
class LatentBookmark:
    """A saved latent space position with metadata."""
    id: str
    name: str
    timestamp: str
    model_path: str
    latent_vector: List[float]
    latent_shape: List[int]
    audio_path: Optional[str]
    duration_seconds: float
    tags: List[str]
    notes: str
    rating: int

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "LatentBookmark":
        return cls(**d)


class FavoritesManager:
    """
    Manage saved latent space discoveries.
    """

    def __init__(
        self,
        favorites_dir: str = "favorites",
        sample_rate: int = 48000,
    ):
        self.favorites_dir = Path(favorites_dir)
        self.sample_rate = sample_rate

        # Create directory structure
        self.bookmarks_file = self.favorites_dir / "latent_bookmarks.json"
        self.audio_dir = self.favorites_dir / "audio"
        self.sessions_dir = self.favorites_dir / "sessions"

        for d in [self.favorites_dir, self.audio_dir, self.sessions_dir]:
            d.mkdir(parents=True, exist_ok=True)

        # Load existing bookmarks
        self.bookmarks: Dict[str, LatentBookmark] = self._load_bookmarks()

        # Current exploration session
        self.current_session: List[Dict] = []
        self.session_start_time = datetime.now()

    def _load_bookmarks(self) -> Dict[str, LatentBookmark]:
        """Load bookmarks from JSON file."""
        if self.bookmarks_file.exists():
            with open(self.bookmarks_file, "r") as f:
                data = json.load(f)
            return {k: LatentBookmark.from_dict(v) for k, v in data.items()}
        return {}

    def _save_bookmarks(self):
        """Save bookmarks to JSON file."""
        data = {k: v.to_dict() for k, v in self.bookmarks.items()}
        with open(self.bookmarks_file, "w") as f:
            json.dump(data, f, indent=2)

    def _generate_id(self, z: torch.Tensor) -> str:
        """Generate unique ID from latent vector."""
        z_bytes = z.cpu().numpy().tobytes()
        return hashlib.md5(z_bytes).hexdigest()[:12]

    def save_favorite(
        self,
        z: torch.Tensor,
        audio: torch.Tensor,
        model_path: str,
        name: Optional[str] = None,
        tags: Optional[List[str]] = None,
        notes: str = "",
        rating: int = 3,
    ) -> str:
        """
        Save a latent position and its generated audio.

        Args:
            z: Latent tensor
            audio: Generated audio tensor
            model_path: Path to the model that generated this
            name: Optional name (auto-generated if not provided)
            tags: Optional list of tags
            notes: Optional notes
            rating: 1-5 rating

        Returns:
            Bookmark ID
        """
        # Generate ID
        bookmark_id = self._generate_id(z)
        timestamp = datetime.now().isoformat()

        # Auto-generate name if not provided
        if name is None:
            name = f"discovery_{timestamp[:10]}_{bookmark_id[:6]}"

        # Save audio file
        audio_filename = f"{bookmark_id}.wav"
        audio_path = self.audio_dir / audio_filename

        # Convert audio tensor to numpy and save
        audio_np = audio.squeeze().cpu().numpy()
        sf.write(audio_path, audio_np, self.sample_rate)

        # Calculate duration
        duration = len(audio_np) / self.sample_rate

        # Create bookmark
        bookmark = LatentBookmark(
            id=bookmark_id,
            name=name,
            timestamp=timestamp,
            model_path=str(model_path),
            latent_vector=z.flatten().cpu().tolist(),
            latent_shape=list(z.shape),
            audio_path=str(audio_path),
            duration_seconds=duration,
            tags=tags or [],
            notes=notes,
            rating=rating,
        )

        # Store and save
        self.bookmarks[bookmark_id] = bookmark
        self._save_bookmarks()

        # Also log to current session
        self.current_session.append(
            {
                "action": "save_favorite",
                "bookmark_id": bookmark_id,
                "timestamp": timestamp,
            }
        )

        print(f"Saved favorite: {name} ({bookmark_id})")
        return bookmark_id

    def load_favorite(self, bookmark_id: str) -> Tuple[torch.Tensor, np.ndarray]:
        """
        Load a saved favorite.

        Returns:
            (latent_tensor, audio_array)
        """
        if bookmark_id not in self.bookmarks:
            raise KeyError(f"Bookmark not found: {bookmark_id}")

        bookmark = self.bookmarks[bookmark_id]

        # Reconstruct latent tensor
        z = torch.tensor(bookmark.latent_vector).reshape(bookmark.latent_shape)

        # Load audio
        audio, _ = sf.read(bookmark.audio_path)

        return z, audio

    def get_latent(self, bookmark_id: str) -> torch.Tensor:
        """Get just the latent tensor from a bookmark."""
        bookmark = self.bookmarks[bookmark_id]
        return torch.tensor(bookmark.latent_vector).reshape(bookmark.latent_shape)

    def list_favorites(
        self,
        tags: Optional[List[str]] = None,
        min_rating: int = 0,
        sort_by: str = "timestamp",
    ) -> List[LatentBookmark]:
        """
        List favorites with optional filtering.

        Args:
            tags: Filter by tags (any match)
            min_rating: Minimum rating to include
            sort_by: 'timestamp', 'rating', or 'name'

        Returns:
            List of matching bookmarks
        """
        results = list(self.bookmarks.values())

        # Filter by tags
        if tags:
            results = [b for b in results if any(t in b.tags for t in tags)]

        # Filter by rating
        results = [b for b in results if b.rating >= min_rating]

        # Sort
        if sort_by == "timestamp":
            results.sort(key=lambda b: b.timestamp, reverse=True)
        elif sort_by == "rating":
            results.sort(key=lambda b: b.rating, reverse=True)
        elif sort_by == "name":
            results.sort(key=lambda b: b.name)

        return results

    def update_favorite(
        self,
        bookmark_id: str,
        name: Optional[str] = None,
        tags: Optional[List[str]] = None,
        notes: Optional[str] = None,
        rating: Optional[int] = None,
    ):
        """Update metadata for a favorite."""
        if bookmark_id not in self.bookmarks:
            raise KeyError(f"Bookmark not found: {bookmark_id}")

        bookmark = self.bookmarks[bookmark_id]

        if name is not None:
            bookmark.name = name
        if tags is not None:
            bookmark.tags = tags
        if notes is not None:
            bookmark.notes = notes
        if rating is not None:
            bookmark.rating = rating

        self._save_bookmarks()

    def delete_favorite(self, bookmark_id: str, delete_audio: bool = True):
        """Delete a favorite."""
        if bookmark_id not in self.bookmarks:
            raise KeyError(f"Bookmark not found: {bookmark_id}")

        bookmark = self.bookmarks[bookmark_id]

        # Delete audio file
        if delete_audio and bookmark.audio_path:
            audio_path = Path(bookmark.audio_path)
            if audio_path.exists():
                audio_path.unlink()

        # Remove from bookmarks
        del self.bookmarks[bookmark_id]
        self._save_bookmarks()

    def interpolate_favorites(
        self,
        bookmark_id_a: str,
        bookmark_id_b: str,
        steps: int = 10,
    ) -> List[torch.Tensor]:
        """
        Create interpolation path between two favorites.

        Returns:
            List of latent tensors along the path
        """
        z_a = self.get_latent(bookmark_id_a)
        z_b = self.get_latent(bookmark_id_b)

        interpolations = []
        for i in range(steps):
            t = i / (steps - 1)
            z_interp = (1 - t) * z_a + t * z_b
            interpolations.append(z_interp)

        return interpolations

    def save_session(self, session_name: Optional[str] = None):
        """Save current exploration session log."""
        if not self.current_session:
            print("No session activity to save")
            return

        if session_name is None:
            session_name = self.session_start_time.strftime("%Y%m%d_%H%M%S")

        session_file = self.sessions_dir / f"session_{session_name}.json"

        session_data = {
            "start_time": self.session_start_time.isoformat(),
            "end_time": datetime.now().isoformat(),
            "activities": self.current_session,
        }

        with open(session_file, "w") as f:
            json.dump(session_data, f, indent=2)

        print(f"Session saved: {session_file}")

        # Start new session
        self.current_session = []
        self.session_start_time = datetime.now()

    def export_favorites_audio(
        self,
        output_dir: str,
        bookmark_ids: Optional[List[str]] = None,
        audio_format: str = "wav",
    ):
        """
        Export audio from favorites to a directory.

        Useful for creating sample packs from your discoveries.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if bookmark_ids is None:
            bookmark_ids = list(self.bookmarks.keys())

        for bid in bookmark_ids:
            if bid not in self.bookmarks:
                continue

            bookmark = self.bookmarks[bid]

            # Load original audio
            audio, sr = sf.read(bookmark.audio_path)

            # Create filename from name + id
            safe_name = "".join(
                c for c in bookmark.name if c.isalnum() or c in "._- "
            )
            output_filename = f"{safe_name}_{bid[:6]}.{audio_format}"
            output_path = output_dir / output_filename

            sf.write(output_path, audio, sr)

        print(f"Exported {len(bookmark_ids)} favorites to {output_dir}")
