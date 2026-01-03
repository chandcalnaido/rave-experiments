#!/usr/bin/env python
"""
Interactive latent space exploration CLI.

Usage:
    python explore_latent.py --model models/exported/my_model.ts --interactive
"""

import argparse
import sys
from pathlib import Path

import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from exploration import LatentExplorer, MIDILatentController, FavoritesManager


def main():
    parser = argparse.ArgumentParser(description="Explore RAVE latent space")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to exported RAVE model (.ts file)",
    )
    parser.add_argument(
        "--favorites-dir",
        type=str,
        default="favorites",
        help="Directory for saving favorites",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=48000,
        help="Audio sample rate",
    )
    parser.add_argument(
        "--latent-dim",
        type=int,
        default=16,
        help="Latent dimension size",
    )
    parser.add_argument(
        "--midi-port",
        type=str,
        default=None,
        help="MIDI port name for controller input",
    )
    parser.add_argument(
        "--list-midi",
        action="store_true",
        help="List available MIDI ports and exit",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start interactive mode",
    )

    args = parser.parse_args()

    # List MIDI ports if requested
    if args.list_midi:
        controller = MIDILatentController(None)  # type: ignore
        ports = controller.list_ports()
        if ports:
            print("Available MIDI ports:")
            for i, port in enumerate(ports):
                print(f"  {i}: {port}")
        else:
            print("No MIDI ports found")
        return

    # Load model
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Error: Model file not found: {model_path}")
        sys.exit(1)

    print(f"Loading model from {model_path}...")
    model = torch.jit.load(str(model_path))
    model.eval()

    # Store model path for metadata
    model._model_path = str(model_path)

    # Create favorites manager
    favorites = FavoritesManager(
        favorites_dir=args.favorites_dir,
        sample_rate=args.sample_rate,
    )

    # Create explorer
    explorer = LatentExplorer(
        model=model,
        favorites_manager=favorites,
        sample_rate=args.sample_rate,
        latent_dim=args.latent_dim,
    )

    print(f"Model loaded. {len(favorites.bookmarks)} existing favorites.")

    # Setup MIDI controller if port specified
    midi_controller = None
    if args.midi_port:
        midi_controller = MIDILatentController(explorer, args.midi_port)
        # Default mapping: CC#74 (D-BEAM) -> dimension 0
        midi_controller.map_cc_to_dimension(74, 0)
        midi_controller.start()

    if args.interactive:
        interactive_mode(explorer, favorites, midi_controller)
    else:
        print("Use --interactive for interactive exploration mode")
        print("Use --list-midi to see available MIDI ports")


def interactive_mode(explorer, favorites, midi_controller=None):
    """Simple interactive command interface."""

    print("\n=== RAVE Latent Explorer ===")
    print("Commands:")
    print("  r           - Randomize latent")
    print("  g           - Generate and play")
    print("  s [name]    - Save current as favorite")
    print("  l           - List favorites")
    print("  load <id>   - Load favorite by ID (partial match ok)")
    print("  d <dim> <v> - Set dimension <dim> to value <v>")
    print("  sweep <dim> - Sweep dimension and preview")
    print("  info        - Show current latent stats")
    print("  stop        - Stop audio playback")
    print("  midi <cc> <dim> - Map MIDI CC to dimension")
    print("  q           - Quit")
    print()

    while True:
        try:
            cmd = input(">>> ").strip().split()
            if not cmd:
                continue

            if cmd[0] == "q":
                break
            elif cmd[0] == "r":
                scale = float(cmd[1]) if len(cmd) > 1 else 1.0
                explorer.randomize(scale)
                explorer.generate()
                explorer.preview()
                print(f"Randomized (scale={scale})")
            elif cmd[0] == "g":
                explorer.generate()
                explorer.preview()
                print("Generated")
            elif cmd[0] == "s":
                name = " ".join(cmd[1:]) if len(cmd) > 1 else None
                bid = explorer.save_current(name=name)
                print(f"Saved: {bid}")
            elif cmd[0] == "l":
                favs = favorites.list_favorites()[:10]
                if not favs:
                    print("  No favorites yet")
                for b in favs:
                    stars = "*" * b.rating
                    print(f"  {b.id[:8]} | {b.name[:30]:<30} | {stars}")
            elif cmd[0] == "load" and len(cmd) > 1:
                # Allow partial ID match
                partial_id = cmd[1]
                matches = [
                    bid for bid in favorites.bookmarks.keys()
                    if bid.startswith(partial_id)
                ]
                if len(matches) == 1:
                    explorer.load_favorite(matches[0])
                    explorer.generate()
                    explorer.preview()
                    print(f"Loaded {matches[0]}")
                elif len(matches) > 1:
                    print(f"Ambiguous ID. Matches: {matches}")
                else:
                    print(f"No match for: {partial_id}")
            elif cmd[0] == "d" and len(cmd) >= 3:
                dim = int(cmd[1])
                val = float(cmd[2])
                explorer.modify_dimension(dim, val)
                explorer.generate()
                explorer.preview()
                print(f"Set dim {dim} = {val}")
            elif cmd[0] == "sweep" and len(cmd) > 1:
                dim = int(cmd[1])
                print(f"Sweeping dimension {dim}...")
                results = explorer.sweep_dimension(dim, save_favorites=False)
                for val, _ in results:
                    print(f"  {val:.2f}", end=" ", flush=True)
                    explorer.modify_dimension(dim, float(val))
                    explorer.generate()
                    explorer.preview(blocking=True)
                print("\nSweep complete")
            elif cmd[0] == "info":
                stats = explorer.get_current_latent_summary()
                print(f"  Shape: {stats['shape']}")
                print(f"  Mean: {stats['mean']:.3f}, Std: {stats['std']:.3f}")
                print(f"  Range: [{stats['min']:.3f}, {stats['max']:.3f}]")
            elif cmd[0] == "stop":
                explorer.stop()
                print("Stopped")
            elif cmd[0] == "midi" and len(cmd) >= 3 and midi_controller:
                cc = int(cmd[1])
                dim = int(cmd[2])
                midi_controller.map_cc_to_dimension(cc, dim)
                print(f"Mapped CC#{cc} -> dim {dim}")
            else:
                print("Unknown command. Type 'q' to quit.")

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error: {e}")

    # Cleanup
    if midi_controller:
        midi_controller.stop()
    favorites.save_session()
    print("Session saved. Goodbye!")


if __name__ == "__main__":
    main()
