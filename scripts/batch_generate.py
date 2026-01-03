#!/usr/bin/env python
"""
Batch generation from saved favorites.

Usage:
    python batch_generate.py --model models/exported/my_model.ts --favorites favorites/latent_bookmarks.json --output output/
"""

import argparse
import sys
from pathlib import Path

import torch
import soundfile as sf
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from exploration import FavoritesManager


def main():
    parser = argparse.ArgumentParser(
        description="Batch generate audio from saved favorites"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to exported RAVE model (.ts file)",
    )
    parser.add_argument(
        "--favorites",
        type=str,
        default="favorites/latent_bookmarks.json",
        help="Path to favorites JSON file or favorites directory",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output directory for generated audio",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=48000,
        help="Audio sample rate",
    )
    parser.add_argument(
        "--min-rating",
        type=int,
        default=0,
        help="Minimum rating to include (0-5)",
    )
    parser.add_argument(
        "--tags",
        type=str,
        nargs="*",
        help="Filter by tags (include favorites with any of these tags)",
    )
    parser.add_argument(
        "--ids",
        type=str,
        nargs="*",
        help="Specific bookmark IDs to generate (partial match ok)",
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Regenerate audio from latents instead of copying saved audio",
    )

    args = parser.parse_args()

    # Determine favorites directory
    favorites_path = Path(args.favorites)
    if favorites_path.is_file():
        favorites_dir = favorites_path.parent
    else:
        favorites_dir = favorites_path

    # Load favorites
    favorites = FavoritesManager(
        favorites_dir=str(favorites_dir),
        sample_rate=args.sample_rate,
    )

    if not favorites.bookmarks:
        print("No favorites found!")
        sys.exit(1)

    print(f"Found {len(favorites.bookmarks)} favorites")

    # Filter favorites
    bookmarks = favorites.list_favorites(
        tags=args.tags,
        min_rating=args.min_rating,
    )

    # Filter by specific IDs if provided
    if args.ids:
        filtered = []
        for b in bookmarks:
            for partial_id in args.ids:
                if b.id.startswith(partial_id):
                    filtered.append(b)
                    break
        bookmarks = filtered

    if not bookmarks:
        print("No favorites match the specified filters")
        sys.exit(1)

    print(f"Generating {len(bookmarks)} favorites...")

    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load model if regenerating
    model = None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.regenerate:
        print(f"Loading model from {args.model}...")
        model = torch.jit.load(args.model)
        model.to(device)
        model.eval()

    # Generate
    for bookmark in tqdm(bookmarks, desc="Generating"):
        # Create safe filename
        safe_name = "".join(
            c for c in bookmark.name if c.isalnum() or c in "._- "
        )
        output_filename = f"{safe_name}_{bookmark.id[:6]}.wav"
        output_path = output_dir / output_filename

        if args.regenerate and model is not None:
            # Regenerate from latent
            z = torch.tensor(bookmark.latent_vector).reshape(bookmark.latent_shape)
            z = z.to(device)

            with torch.no_grad():
                if hasattr(model, "decode"):
                    audio = model.decode(z)
                else:
                    audio = model(z)

            audio_np = audio.squeeze().cpu().numpy()
            sf.write(output_path, audio_np, args.sample_rate)
        else:
            # Copy existing audio
            if bookmark.audio_path and Path(bookmark.audio_path).exists():
                audio, sr = sf.read(bookmark.audio_path)
                sf.write(output_path, audio, sr)
            else:
                print(f"Warning: No audio file for {bookmark.id}, skipping")
                continue

    print(f"\nGenerated {len(bookmarks)} files to {output_dir}")


if __name__ == "__main__":
    main()
