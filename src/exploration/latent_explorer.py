"""
Interactive latent space exploration tools.
"""

from typing import Optional, List, Tuple

import torch
import numpy as np
import sounddevice as sd

from .favorites_manager import FavoritesManager


class LatentExplorer:
    """
    Interactive exploration of RAVE latent space with real-time audio preview.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        favorites_manager: FavoritesManager,
        sample_rate: int = 48000,
        device: Optional[str] = None,
        latent_dim: int = 16,
        latent_length: int = 128,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model = model.to(device)
        self.model.eval()
        self.favorites = favorites_manager
        self.sample_rate = sample_rate
        self.device = device
        self.latent_dim = latent_dim
        self.latent_length = latent_length

        # Current state
        self.current_z = torch.zeros(1, latent_dim, latent_length, device=device)
        self.current_audio: Optional[torch.Tensor] = None

        # Model path for metadata
        self._model_path = getattr(model, "_model_path", "unknown")

    def set_latent(self, z: torch.Tensor):
        """Set current latent position."""
        self.current_z = z.to(self.device)
        if self.current_z.dim() == 1:
            self.current_z = self.current_z.unsqueeze(0).unsqueeze(-1)
            self.current_z = self.current_z.expand(-1, -1, self.latent_length)
        elif self.current_z.dim() == 2:
            self.current_z = self.current_z.unsqueeze(0)
        # Clear cached audio since latent changed
        self.current_audio = None

    def modify_dimension(self, dim: int, value: float, relative: bool = False):
        """
        Modify a specific latent dimension.

        Args:
            dim: Which dimension to modify
            value: New value (or delta if relative=True)
            relative: If True, add value to current; if False, set absolute
        """
        if dim < 0 or dim >= self.latent_dim:
            raise ValueError(f"Dimension {dim} out of range [0, {self.latent_dim})")

        if relative:
            self.current_z[:, dim, :] += value
        else:
            self.current_z[:, dim, :] = value
        # Clear cached audio
        self.current_audio = None

    def randomize(self, scale: float = 1.0):
        """Randomize current latent position."""
        self.current_z = torch.randn_like(self.current_z) * scale
        self.current_audio = None

    def generate(self) -> torch.Tensor:
        """Generate audio from current latent position."""
        with torch.no_grad():
            # RAVE exported models typically have decode() method
            if hasattr(self.model, "decode"):
                audio = self.model.decode(self.current_z)
            else:
                # Fallback: try forward pass
                audio = self.model(self.current_z)

        self.current_audio = audio.squeeze().cpu()
        return self.current_audio

    def preview(self, blocking: bool = False):
        """Play current generation."""
        if self.current_audio is None:
            self.generate()

        audio_np = self.current_audio.numpy()

        if blocking:
            sd.play(audio_np, self.sample_rate)
            sd.wait()
        else:
            sd.play(audio_np, self.sample_rate)

    def stop(self):
        """Stop audio playback."""
        sd.stop()

    def save_current(
        self,
        name: Optional[str] = None,
        tags: Optional[List[str]] = None,
        notes: str = "",
        rating: int = 3,
    ) -> str:
        """Save current position to favorites."""
        if self.current_audio is None:
            self.generate()

        return self.favorites.save_favorite(
            z=self.current_z,
            audio=self.current_audio,
            model_path=str(self._model_path),
            name=name,
            tags=tags,
            notes=notes,
            rating=rating,
        )

    def load_favorite(self, bookmark_id: str):
        """Load a favorite as current position."""
        z, _ = self.favorites.load_favorite(bookmark_id)
        self.set_latent(z)

    def sweep_dimension(
        self,
        dim: int,
        start: float = -2.0,
        end: float = 2.0,
        steps: int = 10,
        save_favorites: bool = False,
    ) -> List[Tuple[float, torch.Tensor]]:
        """
        Sweep through values of one dimension, generating at each step.

        Returns:
            List of (value, audio_tensor) tuples
        """
        results = []
        original_value = self.current_z[:, dim, :].mean().item()

        for i, value in enumerate(np.linspace(start, end, steps)):
            self.modify_dimension(dim, float(value), relative=False)
            audio = self.generate()
            results.append((value, audio.clone()))

            if save_favorites:
                self.save_current(
                    name=f"dim{dim}_sweep_{i}",
                    tags=["sweep", f"dim{dim}"],
                    notes=f"Dimension {dim} sweep, value={value:.2f}",
                )

        # Restore original
        self.modify_dimension(dim, original_value, relative=False)

        return results

    def get_current_latent_summary(self) -> dict:
        """Get summary statistics of current latent position."""
        z_np = self.current_z.cpu().numpy()
        return {
            "shape": list(self.current_z.shape),
            "mean": float(z_np.mean()),
            "std": float(z_np.std()),
            "min": float(z_np.min()),
            "max": float(z_np.max()),
            "per_dim_mean": z_np.mean(axis=(0, 2)).tolist(),
        }


class MIDILatentController:
    """
    Control latent exploration via MIDI input (e.g., from HPD-20).

    Maps CC values to latent dimensions.
    """

    def __init__(
        self,
        explorer: LatentExplorer,
        midi_port: Optional[str] = None,
    ):
        self.explorer = explorer
        self.midi_port = midi_port

        # CC to latent dimension mapping
        self.cc_to_dim: dict = {}
        self.latent_scale = 4.0  # Map 0-127 to -scale to +scale

        self._running = False
        self.midi_in = None

    def map_cc_to_dimension(self, cc_number: int, latent_dim: int):
        """Map a MIDI CC to control a latent dimension."""
        self.cc_to_dim[cc_number] = latent_dim

    def _cc_to_value(self, cc_value: int) -> float:
        """Convert MIDI CC (0-127) to latent value."""
        return (cc_value / 127.0 - 0.5) * 2 * self.latent_scale

    def list_ports(self) -> List[str]:
        """List available MIDI input ports."""
        try:
            import rtmidi

            midi_in = rtmidi.MidiIn()
            ports = midi_in.get_ports()
            midi_in.delete()
            return ports
        except ImportError:
            print("python-rtmidi not installed. Install with: pip install python-rtmidi")
            return []

    def start(self):
        """Start listening for MIDI input."""
        try:
            import rtmidi
        except ImportError:
            raise ImportError(
                "python-rtmidi required for MIDI control. "
                "Install with: pip install python-rtmidi"
            )

        self.midi_in = rtmidi.MidiIn()

        # Open port
        if self.midi_port:
            ports = self.midi_in.get_ports()
            port_idx = next(
                (i for i, p in enumerate(ports) if self.midi_port in p),
                None,
            )
            if port_idx is not None:
                self.midi_in.open_port(port_idx)
                print(f"Opened MIDI port: {ports[port_idx]}")
            else:
                print(f"MIDI port '{self.midi_port}' not found. Available: {ports}")
                return
        else:
            if self.midi_in.get_port_count() > 0:
                port_name = self.midi_in.get_port_name(0)
                self.midi_in.open_port(0)
                print(f"Opened first available MIDI port: {port_name}")
            else:
                print("No MIDI ports available")
                return

        # Set callback
        self.midi_in.set_callback(self._midi_callback)
        self._running = True
        print("MIDI controller started")

    def stop(self):
        """Stop MIDI input."""
        self._running = False
        if self.midi_in:
            self.midi_in.close_port()
            self.midi_in = None
            print("MIDI controller stopped")

    def _midi_callback(self, message, data):
        """Handle incoming MIDI messages."""
        if not self._running:
            return

        msg, delta_time = message

        if len(msg) >= 3:
            status = msg[0] & 0xF0

            # Control Change
            if status == 0xB0:
                cc_number = msg[1]
                cc_value = msg[2]

                # Check if this CC controls a latent dimension
                if cc_number in self.cc_to_dim:
                    dim = self.cc_to_dim[cc_number]
                    value = self._cc_to_value(cc_value)
                    self.explorer.modify_dimension(dim, value, relative=False)
                    self.explorer.generate()
                    self.explorer.preview(blocking=False)
                    print(f"CC#{cc_number} -> dim{dim} = {value:.2f}")
