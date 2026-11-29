"""CPU checks for subsetting a STAR without changing the original input."""

import pandas as pd
import pytest
import starfile

from smoke_particles import write_smoke_star


@pytest.mark.parametrize("with_optics", [False, True])
def test_smoke_star_preserves_metadata_and_one_batch(tmp_path, with_optics):
    source = tmp_path / "source.star"
    output = tmp_path / "smoke.star"
    particles = pd.DataFrame({
        "rlnImageName": [f"{i + 1:06d}@particles/run.mrcs" for i in range(35)],
        "rlnAngleRot": [i * 0.23456789012345 for i in range(35)],
        "rlnDefocusU": [12000.0 + i for i in range(35)],
        "rlnOpticsGroup": [1] * 35,
    })
    particle_block = "particles" if with_optics else "images"
    tables = {particle_block: particles}
    if with_optics:
        tables["optics"] = pd.DataFrame({"rlnOpticsGroup": [1], "rlnImagePixelSize": [1.073]})
    starfile.write(tables, source, float_format="%.17g")
    before = source.read_bytes()

    write_smoke_star(source, output)

    original = starfile.read(source, always_dict=True)
    smoke = starfile.read(output, always_dict=True)
    assert source.read_bytes() == before
    assert smoke.keys() == original.keys()
    pd.testing.assert_frame_equal(smoke[particle_block], original[particle_block].iloc[:32])
    if with_optics:
        pd.testing.assert_frame_equal(smoke["optics"], original["optics"])
    with pytest.raises(FileExistsError):
        write_smoke_star(source, output)


def test_smoke_star_rejects_short_input(tmp_path):
    source = tmp_path / "small.star"
    output = tmp_path / "smoke.star"
    starfile.write({"images": pd.DataFrame({"rlnImageName": ["000001@particles/run.mrcs"]})}, source)
    with pytest.raises(ValueError, match="32 particles"):
        write_smoke_star(source, output)
    assert not output.exists()
