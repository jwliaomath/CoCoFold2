"""Take one optimizer batch from a real STAR while retaining its metadata."""

from pathlib import Path
from tempfile import TemporaryDirectory


def write_smoke_star(source: Path, destination: Path, count: int = 32) -> None:
    """Copy a particle prefix and preserve the original stack references."""
    import starfile

    if count < 1:
        raise ValueError("The smoke particle count must be positive")
    tables = starfile.read(source, always_dict=True)
    candidates = [name for name, table in tables.items()
                  if hasattr(table, "columns") and "rlnImageName" in table.columns]
    if len(candidates) != 1:
        raise ValueError(f"Expected one particle table with rlnImageName in {source}")
    name, = candidates
    particles = tables[name]
    if len(particles) < count:
        raise ValueError(f"Need {count} particles for one complete smoke batch in {source}")
    subset = particles.iloc[:count].copy()
    if len(tables) == 1 and name in (0, ""):
        tables = {"images": subset}
    else:
        tables[name] = subset

    with TemporaryDirectory(dir=destination.parent) as work:
        staged = Path(work) / "smoke.star"
        starfile.write(tables, staged, float_format="%.17g")
        content = staged.read_bytes()
    with destination.open("xb") as stream:
        stream.write(content)
